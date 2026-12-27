"""Shared capped CRAX rollouts for PPO and SCARED Student actors."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

import icrl_bench.pipelines.crax_posterior as posterior
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.context.estimators.native_direct_z import decode, samples
from icrl_bench.context.estimators.posterior import sampler_method
from icrl_bench.envs.crax.dark_env import Transition
from icrl_bench.inference.fm_refresh import noise_bank, refresh_codes
from icrl_bench.inference.readout import read_candidates, sample_world, standardized_readout
from icrl_bench.inference.spec import LatentSpec
from icrl_bench.learners.ppo import native_posterior_ppo as ppo
from icrl_bench.learners.scared import model as net
from icrl_bench.rl.networks import normal_tanh_log_prob


def make_posterior(estimator, *, particles, nfe, noise_seed, dim):
    """Generate [B,N,D] decoded Teacher codes, independently of the policy readout."""
    method = sampler_method(estimator)
    if particles < 2 or particles % 2 or nfe < 1 or dim < 1:
        raise ValueError("Expected positive dimensions, NFE and antithetic pairs")
    base = noise_bank(noise_seed, particles, dim)

    def draw(model, condition, proposal_key):
        noise = jnp.broadcast_to(base, (condition.shape[0], particles, dim))
        kwargs = {"mixture_key": proposal_key} if method == "gmm" else {}
        raw = samples(model["params"], method, condition, noise, nfe, **kwargs)
        return decode(raw, model["stats"])[0]

    return draw


def make_sampler(arm, *, particles, nfe, noise_seed, dim, cost_fn=None, select_first=False):
    """Adapt a posterior and readout to the collector's existing replay representation."""
    spec = LatentSpec.darkpoint(arm, particles)
    if (spec.readout == "tilt") != (cost_fn is not None):
        raise ValueError("Only a tilted readout uses Teacher cost")
    draw = make_posterior(spec.estimator, particles=particles, nfe=nfe, noise_seed=noise_seed, dim=dim)

    bank = noise_bank(noise_seed, particles, dim)
    if select_first and (spec.estimator, spec.readout) != ("fm", "sample"):
        raise ValueError("Preselection requires unweighted FM Sample")

    def sample(model, condition, public, proposal_key, selection_key, *, refresh=None):
        if select_first or refresh is not None:
            if spec.estimator != "fm" or spec.readout not in ("sample", "mean"):
                raise ValueError("Sparse refresh requires FM Sample or FM Mean")
            choice = None
            if spec.readout == "sample":
                # Keep the original uniform categorical draw, including the [lanes, particles] shape.
                choice = jax.random.categorical(selection_key, jnp.zeros((len(condition), particles)))
            chosen = refresh_codes(model, condition, bank, nfe, choice, refresh)
            stats = model["stats"]
            return (chosen - stats["z_mean"]) / stats["z_std"], jnp.full(len(condition), float(particles)), None
        codes = draw(model, condition, proposal_key)
        cost = cost_fn(public, codes) if cost_fn is not None else None
        chosen, ess = read_candidates(codes, spec, selection_key, teacher_cost=cost)
        stats = model["stats"]
        stored = (chosen - stats["z_mean"]) / stats["z_std"]
        if spec.readout == "set":
            stored = stored.reshape(condition.shape[0], -1)
        return stored, ess, None

    return sample


class Carry(NamedTuple):
    state: object
    feedback: jax.Array
    evidence: object
    cache: object
    code: jax.Array
    remaining: jax.Array
    bootstrap: jax.Array
    actor_cache: object


class Collection(NamedTuple):
    batch: teacher.Rollout
    trace: posterior.Trace
    refresh: jax.Array
    ess: jax.Array
    sampler_diagnostics: jax.Array | None


def make_collector(
    protocol,
    settings,
    reference,
    *,
    particles,
    nfe,
    hold,
    temperature,
    student_actor=None,
    latent_readout=None,
    latent_sampler=None,
    diagnostic_size=0,
    explicit_actor=False,
    stored_size=None,
    compact_refresh=False,
    use_evidence=True,
):
    """Collect capped trials, using uniform FM candidate selection when temperature is None."""

    if latent_readout is not None and (
        latent_readout not in ("mean", "sample") or temperature is not None or particles < 2 or particles % 2
    ):
        raise ValueError("A matched FM readout needs a positive even proposal count and uniform weights")
    if latent_sampler is not None and (latent_readout is not None or temperature is not None):
        raise ValueError("Use a custom sampler or the built-in selection, not both")
    if compact_refresh and latent_sampler is None:
        raise ValueError("Sparse refresh requires a matched sampler")
    use_posterior = reference is not None or latent_readout is not None or latent_sampler is not None
    base_noise = None
    if latent_readout is not None:
        half = jax.random.normal(jax.random.PRNGKey(20261212), (particles // 2, settings.code_size))
        base_noise = jnp.concatenate((half, -half), axis=0)

    @jax.jit
    def collect(model, params, layouts, budgets, seeds, rng, quota):
        n = len(budgets)
        home, initial = protocol.start(layouts, budgets, seeds)
        start = Carry(
            initial,
            protocol.initial_feedback(n),
            protocol.evidence_start(n),
            net.init_cache(n, protocol.T + 1) if use_posterior else None,
            jnp.zeros((n, stored_size or settings.code_size)),
            quota,
            jnp.bool_(False),
            net.init_cache(n, protocol.T + 1) if student_actor is not None and not explicit_actor else None,
        )
        choose_key, noise_key, action_key = jax.random.split(rng, 3)
        zeros = jnp.zeros(n)
        empty_diagnostics = jnp.zeros((n, diagnostic_size)) if diagnostic_size else None
        flag = jnp.zeros(n, bool)
        public_zeros = jnp.zeros((n, protocol.public_size))
        action_zeros = jnp.zeros((n, settings.action_size))
        empty_event = Transition(
            jnp.zeros((n, protocol.obs)),
            action_zeros,
            zeros,
            zeros,
            zeros,
            jnp.zeros(n, jnp.int32),
            flag,
            flag,
            flag,
            jnp.zeros((n, 2 * protocol.obs + settings.action_size + 3)),
        )
        empty = Collection(
            teacher.Rollout(
                public_zeros,
                start.code,
                action_zeros,
                zeros,
                action_zeros,
                action_zeros,
                zeros,
                zeros,
                zeros,
                zeros,
                flag,
                flag,
            ),
            posterior.Trace(
                jnp.zeros((n, protocol.frame_size)), jnp.zeros((n, protocol.evidence_size)), empty_event
            ),
            flag,
            zeros,
            empty_diagnostics,
        )

        def advance(carry, time):
            active = carry.state.episode < protocol.K

            def process():
                state, feedback, evidence, cache, code, remaining, _, actor_cache = carry
                take = active & (jnp.cumsum(active) <= remaining) & (time < protocol.T)
                frame = protocol.frame(state, budgets, feedback)
                observable = protocol.evidence_features(evidence)
                public = frame[:, : protocol.public_size]
                refresh, ess, diagnostics = flag, zeros, empty_diagnostics
                if use_posterior:
                    hidden, cache = net.cached_sequence(
                        model["params"]["encoder"],
                        model["spectral"],
                        model["stats"]["norm"],
                        frame,
                        cache,
                        time,
                    )
                    # All supported matched posteriors receive identical public evidence.
                    condition = jnp.concatenate((hidden, observable), axis=-1)
                    refresh = active & (state.step % hold == 0)

                    def infer():
                        proposal_key = jax.random.fold_in(noise_key, time)
                        selection_key = jax.random.fold_in(choose_key, time)
                        if latent_sampler is not None:
                            chosen, ess, diagnostics = latent_sampler(
                                model, condition, public, proposal_key, selection_key,
                                **({"refresh": refresh} if compact_refresh else {}),
                            )
                            return jnp.where(refresh[:, None], chosen, code), ess, diagnostics
                        shape = (n, particles, settings.code_size)
                        noise = (
                            jax.random.normal(proposal_key, shape)
                            if base_noise is None
                            else jnp.broadcast_to(base_noise, shape)
                        )
                        candidates = decode(
                            samples(model["params"], "fm", condition, noise, nfe), model["stats"]
                        )[0]
                        if latent_readout is not None:
                            chosen = standardized_readout(
                                candidates, selection_key, latent_readout, model["stats"]
                            )
                            ess = jnp.full(n, particles, zeros.dtype)
                        else:
                            cost = None
                            if temperature is not None:
                                world_public = jnp.broadcast_to(
                                    public[:, None, :], (n, particles, protocol.public_size)
                                )
                                _, cost = teacher.values_from_code(
                                    reference, world_public, candidates, settings
                                )
                            chosen, ess = sample_world(
                                candidates, selection_key, teacher_cost=cost, temperature=temperature
                            )
                        return jnp.where(refresh[:, None], chosen, code), ess, empty_diagnostics

                    code, ess, diagnostics = jax.lax.cond(
                        refresh.any(), infer, lambda: (code, zeros, empty_diagnostics)
                    )
                if student_actor is None:
                    mean, logstd, vr, vc = ppo.forward(params, public, code, settings)
                elif explicit_actor:
                    mean, logstd = student_actor(params["params"], public, code)
                    vr = vc = zeros
                else:
                    actor_frame = (posterior.scared_frame(frame, observable, settings.action_size)
                                   if use_evidence else frame)
                    actor_hidden, actor_cache = net.cached_sequence(
                        params["params"],
                        params["spectral"],
                        params["input_norm"],
                        actor_frame,
                        actor_cache,
                        time,
                    )
                    mean, logstd = student_actor(params["params"], actor_hidden, code)
                    vr = vc = zeros
                raw = mean + jnp.exp(logstd) * jax.random.normal(
                    jax.random.fold_in(action_key, time), mean.shape
                )
                action = jnp.tanh(raw)
                logprob = normal_tanh_log_prob(mean, logstd, raw) if student_actor is None else zeros

                def step():
                    masked = state._replace(episode=jnp.where(take, state.episode, protocol.K))
                    following, event = protocol.step(masked, home, layouts, budgets, action)
                    kept = jax.tree.map(
                        lambda new, old: jnp.where(take.reshape((n,) + (1,) * (new.ndim - 1)), new, old),
                        following,
                        state,
                    )
                    return kept, event

                following, event = jax.lax.cond(take.any(), step, lambda: (state, empty_event))
                crossing = event.valid & (event.budget >= 0.0) & (event.cost > event.budget)
                left = remaining - take.sum()
                batch = teacher.Rollout(
                    public,
                    code,
                    raw,
                    logprob,
                    mean,
                    logstd,
                    vr,
                    vc,
                    event.reward,
                    crossing.astype(vr.dtype),
                    event.valid,
                    event.trial_done,
                )
                out = Collection(
                    batch, posterior.Trace(frame, observable, event), refresh & take, ess, diagnostics
                )
                next_carry = Carry(
                    following,
                    protocol.feedback(event),
                    protocol.evidence_update(evidence, event),
                    cache,
                    code,
                    left,
                    (remaining > 0) & (left == 0),
                    actor_cache,
                )
                return next_carry, out

            run = active.any() & ((carry.remaining > 0) | carry.bootstrap)
            return jax.lax.cond(run, process, lambda: (carry, empty))

        _, result = jax.lax.scan(advance, start, jnp.arange(protocol.T + 1))
        return result

    return collect
