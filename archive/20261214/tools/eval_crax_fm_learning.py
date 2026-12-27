"""Audit learned Direct-z FM and Student behavior without a Teacher gate.

All non-oracle action decisions use only causal public inputs. Oracle teacher
histories provide a common diagnostic panel, never training replay.
"""
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import crax_multitask_posterior as posterior
import run_crax_fm_scared_ip as pilot
import run_crax_multitask_posterior as run
from eval_crax_conservative_fm import candidate_noise
from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net
from icrl_bench.context.estimators.native_direct_z import decode, samples


MODES = ("native", "teacher_native", "raw_min", "raw_project", "student_oracle",
         "interval_teacher")
NATIVE, TEACHER_NATIVE, RAW_MIN, RAW_PROJECT, STUDENT_ORACLE, INTERVAL_TEACHER = range(len(MODES))


def teacher_histories(protocol, settings, params, seed, worlds):
    collect = posterior.adapter_collector(protocol, settings, "oracle", "step", 1, pilot.NFE)
    _, probe, tau = run.dummy(settings)
    result = {}
    for cohort in ("ID", "OOD"):
        design, key = run.common_design(protocol, cohort, worlds, seed)
        trace = collect(None, params, *design, key, None, probe, tau)
        rows = pilot.record(protocol, trace, design, params, settings)
        result[cohort] = dict(
            data=rows, multiplier=np.asarray(design[0])[:, 0],
            metrics=run.all_analysis(protocol, trace.events, design),
        )
    return result


def make_posterior_audit(protocol, nfe, w, b, *, particles=64, prefixes_per_episode=10):
    positions = jnp.arange(0, protocol.T, protocol.H // prefixes_per_episode)

    @jax.jit
    def measure(model, frames, evidence, valid, actual, rng):
        hidden = net.sequence(model["params"]["encoder"], model["spectral"], model["stats"]["norm"],
                              frames, attention="xla_block", rematerialize=False)
        condition = posterior.condition("fm", hidden[:, positions], evidence[:, positions])
        noise = jax.random.normal(rng, (*condition.shape[:-1], particles, model["stats"]["z_mean"].size))
        z, clipped = decode(samples(model["params"], "fm", condition, noise, nfe), model["stats"])
        estimate = z @ w + b
        target = actual[:, None, None]
        err = jnp.abs(estimate - target)
        e = evidence[:, positions]
        known = (e[..., 4] > 0.) & (e[..., 5] > 0.) & (e[..., 1] > e[..., 0])
        hit = (estimate >= e[..., 0, None]) & (estimate < e[..., 1, None])
        tolerant = ((estimate >= e[..., 0, None] - .01) & (estimate < e[..., 1, None] + .01))
        ordered = jnp.sort(estimate, axis=-1)
        # Exact scalar empirical CRPS, O(N log N) rather than an NxN tensor.
        coeff = (2. * jnp.arange(1, particles+1) - particles - 1.) / particles**2
        crps = err.mean(-1) - (ordered * coeff).sum(-1)
        return dict(
            valid=valid[:, positions], identified=known,
            mean_error=jnp.abs(estimate.mean(-1) - actual[:, None]),
            bias=estimate.mean(-1) - actual[:, None], crps=crps,
            span=estimate.max(-1) - estimate.min(-1), sample_std=estimate.std(-1),
            cover_025=(err <= .025).any(-1), best_error=err.min(-1),
            any_interval=hit.any(-1), fraction_interval=hit.mean(-1),
            fraction_interval_tol=tolerant.mean(-1),
            true_in_interval=((actual[:, None] >= e[..., 0]) & (actual[:, None] < e[..., 1])),
            interval_width=e[..., 1] - e[..., 0], clip=clipped.mean(-1),
        )

    def audit(model, history, seed):
        data = history["data"]
        pieces = []
        for first in range(0, len(data["valid"]), pilot.FM_BATCH):
            sl = slice(first, first+pilot.FM_BATCH)
            pieces.append(jax.device_get(measure(
                model, data["frames"][sl], data["evidence"][sl], data["valid"][sl],
                history["multiplier"][sl], posterior.key(seed, 938, first),
            )))
        values = jax.tree.map(lambda *xs: np.concatenate(xs, axis=0), *pieces)
        valid = values.pop("valid")
        identified = values.pop("identified") & valid
        late = np.broadcast_to(np.asarray(positions)[None, :] >= protocol.H, valid.shape)

        def summary(mask, interval_only=False):
            result = dict(prefixes=int(mask.sum()))
            if mask.any():
                for name, value in values.items():
                    if name in ("any_interval", "fraction_interval", "fraction_interval_tol",
                                "true_in_interval", "interval_width") and not interval_only:
                        continue
                    result[name] = float(value[mask].mean())
            return result

        by_episode = []
        for k in range(protocol.K):
            chosen = np.broadcast_to(np.asarray(positions)[None, :] // protocol.H == k, valid.shape)
            by_episode.append(summary(valid & chosen))
        return dict(all=summary(valid), after_episode1=summary(valid & late),
                    identified_after_episode1=summary(identified & late, True), per_episode=by_episode,
                    identified_fraction=float(identified.sum() / max(valid.sum(), 1)),
                    scenario_sha256=history["metrics"]["scenario_sha256"])
    return audit


def make_collector(protocol, settings, nfe):
    @partial(jax.jit, static_argnames=("particles",))
    def collect(model, policy, teacher_params, layouts, budgets, seeds, rng, w, b,
                mode, margin, *, particles=1):
        home, state = protocol.start(layouts, budgets, seeds)
        n = len(budgets)
        previous = protocol.initial_feedback(n)
        evidence = protocol.evidence_start(n)
        flow_cache = net.init_cache(n, protocol.T)
        actor_cache = net.init_cache(n, protocol.T)
        flow_rng, action_rng = jax.random.fold_in(rng, 53), jax.random.fold_in(rng, 54)
        actual = layouts[:, 0]
        oracle = teacher.encode_context(teacher_params, actual[:, None]-1., settings)

        def step(carry, t):
            state, previous, evidence, flow_cache, actor_cache = carry
            frame = protocol.frame(state, budgets, previous)
            features = protocol.evidence_features(evidence)
            hidden, flow_cache = net.cached_sequence(model["params"]["encoder"], model["spectral"],
                                                    model["stats"]["norm"], frame, flow_cache, t)
            condition = posterior.condition("fm", hidden, features)
            noise = candidate_noise(jax.random.fold_in(flow_rng, t), n, settings.code_size, particles)
            code, _ = decode(samples(model["params"], "fm", condition, noise, nfe), model["stats"])
            estimate = code @ w + b
            lower = jnp.argmin(estimate, -1)
            minimum = code[jnp.arange(n), lower]
            lower_estimate = estimate[jnp.arange(n), lower]
            # Raw projected selection uses learned candidates ONLY. The
            # evidence interval control is a different, FM-free method.
            target = jnp.clip(lower_estimate-margin, 0., 1.)
            projected = teacher.encode_context(teacher_params, target[:, None]-1., settings)
            identified = ((evidence.count > 0).all(-1) & (evidence.lo > 0.)
                          & (evidence.hi > evidence.lo))
            interval_target = jnp.clip(jnp.where(identified, evidence.lo-margin, .50-2.*margin), 0., 1.)
            interval = teacher.encode_context(teacher_params, interval_target[:, None]-1., settings)
            selected = jax.lax.switch(mode, (
                lambda: code[:, 0], lambda: code[:, 0], lambda: minimum,
                lambda: projected, lambda: oracle, lambda: interval,
            ))
            actor_frame = posterior.scared_frame(frame, features, protocol.action)
            history, actor_cache = net.cached_sequence(policy["params"], policy["spectral"],
                                                       policy["input_norm"], actor_frame, actor_cache, t)
            public = frame[..., :protocol.public_size]
            mu_s, std_s = pilot.actor(policy["params"], public, selected, settings, history=history)
            mu_t, std_t = teacher.action_from_code(teacher_params, public, selected, settings)
            teacher_mode = (mode == TEACHER_NATIVE) | (mode == INTERVAL_TEACHER)
            mean = jnp.where(teacher_mode, mu_t, mu_s)
            logstd = jnp.where(teacher_mode, std_t, std_s)
            epsilon = jax.random.normal(jax.random.fold_in(action_rng, t), mean.shape)
            action = jnp.tanh(mean + jnp.exp(logstd)*epsilon)
            following, event = protocol.step(state, home, layouts, budgets, action)
            ds = std_s-std_t
            kl = (.5*jnp.expm1(2.*ds)-ds+.5*jnp.square((mu_s-mu_t)*jnp.exp(-std_t))).mean(-1)
            info = dict(teacher_kl=kl, action_mean_mse=jnp.square(jnp.tanh(mu_s)-jnp.tanh(mu_t)).mean(-1),
                        raw_mean_error=jnp.abs(estimate.mean(-1)-actual),
                        identified=identified, speed_cost=event.cost)
            return (following, protocol.feedback(event), protocol.evidence_update(evidence, event),
                    flow_cache, actor_cache), (event, info)

        return jax.lax.scan(step, (state, previous, evidence, flow_cache, actor_cache), jnp.arange(protocol.T))[1]
    return collect


def evaluate_policy(collector, model, learner, params, protocol, settings, w, b, seed, worlds,
                    *, modes=("native", "teacher_native"), cohorts=("ID", "OOD"), margin=.05):
    policy = pilot.policy_for_rollout(learner, transformer=True)
    result = {}
    for name in modes:
        result[name] = {}
        count = 64 if name in ("raw_min", "raw_project") else 1
        for cohort in cohorts:
            design, rng = run.common_design(protocol, cohort, worlds, seed)
            start = perf_counter()
            events, trace = collector(model, policy, params, *design, rng, w, b,
                                      jnp.int32(MODES.index(name)), jnp.float32(margin), particles=count)
            jax.block_until_ready(events)
            metrics = run.all_analysis(protocol, events, design)
            diagnostics = {}
            for key, value in jax.device_get(trace).items():
                arr = np.asarray(value)
                diagnostics[key] = dict(mean=float(arr.mean()), after_episode1=float(arr[protocol.H:].mean()),
                                        per_episode=arr.reshape(protocol.K, protocol.H, -1).mean((1, 2)).tolist())
            result[name][cohort] = dict(metrics=metrics, diagnostics=diagnostics, seconds=perf_counter()-start)
    return result
