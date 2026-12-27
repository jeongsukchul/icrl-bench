"""Fixed-K, original-latent GMMVI with a bounded joint distribution update.

This module is opt-in. Importing/initializing it never monkey-patches the
canonical GMM network factories, changes PPO, or edits a global configuration.
It ports the tested latent_gate formulation, including the existing score,
dual, state-continuity and first-seven-latest-batch semantics.

Gaussian-component and categorical IDs stay aligned. Both joint KL directions
and every component's KL are bounded by the numerical transition gate. This
does not constitute a safety guarantee or a proof of policy convergence.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from icrl_bench.samplers.gmmvi import BoundedGMMVISampler, GMMVISamplerUpdate
from icrl_bench.samplers.gmmvi_core.least_squares import setup_quad_regression
from icrl_bench.samplers.gmmvi_core.network import GMMTrainingState, cfg
from icrl_bench.samplers.gmmvi_core.stable_ng_update import get_ng_update_fns
from icrl_bench.samplers.gmmvi_core.stable_numerics import REGULARIZER_INITIAL, masked_log_softmax
from icrl_bench.samplers.gmmvi_core.stable_weight_update import setup_weight_update_fn
from icrl_bench.samplers.gmmvi_core.transition_guard import (
    TRANSITION_IMPLEMENTATION,
    Gate,
    GateDiagnostics,
    Limits,
    empty_gate,
    gate_proposal,
    log_forward_jacobian,
)


class SampleTrace(NamedTuple):
    """Actual generating latent samples/density, not arctanh(rounded x)."""

    component_ids: object
    latents: object
    latent_logq: object

    def __add__(self, value):
        return self._replace(component_ids=self.component_ids + value)

    def __sub__(self, value):
        return self._replace(component_ids=self.component_ids - value)


class LatentHistory(NamedTuple):
    samples: object
    scores: object
    behavior_logpdf: object
    write_update: object
    count: object
    beta: object
    latents: object
    current_latents: object
    current_logq: object


StableGMMVISamplerState = NamedTuple(
    "StableGMMVISamplerState",
    [(name, object) for name in GMMTrainingState._fields] + [("history", LatentHistory), ("gate", Gate)],
)


class StabilizedGMMVISampler(BoundedGMMVISampler):
    """A fixed-component MORE sampler with exact generating-latent history.

    The history stores pre-beta scores and the original proposal log q(z).
    Current beta is reapplied to every historical score. Proposal importance
    weighting does NOT correct historical-policy score staleness.

    Full covariance, self-normalized IW and temperature=1 are the validated
    formulation. Dynamic component addition/deletion is intentionally unused.
    """

    def __init__(
        self,
        low,
        high,
        *,
        num_components=20,
        init_std=0.1,
        target_beta=-20.0,
        num_envs=256,
        history_batches=8,
        limits=Limits(),
        weight_stepsize=1e-3,
    ):
        if isinstance(history_batches, bool) or not isinstance(history_batches, int) or history_batches < 1:
            raise ValueError("history_batches must be a positive integer")
        if int(num_envs) < 1 or int(num_components) < 1:
            raise ValueError("Positive num_envs and num_components required")
        if (
            not (0 < limits.joint <= limits.component <= 1)
            or limits.max_backtracks < 0
            or not jnp.isfinite(limits.max_weight_delta)
            or not 0 < limits.max_weight_delta <= 1
        ):
            raise ValueError("Require 0 < joint KL <= component KL <= 1 and nonnegative backtracks")
        if not jnp.isfinite(weight_stepsize) or weight_stepsize <= 0:
            raise ValueError("weight_stepsize must be finite and positive")
        if (
            bool(cfg.use_diagonal_convs)
            or not bool(cfg.use_self_normalized_importance_weights)
            or float(cfg.temperature) != 1.0
        ):
            raise ValueError(
                "Validated stabilized GMMVI requires full covariance, self-normalized IW, temperature=1"
            )
        super().__init__(
            low,
            high,
            num_components=num_components,
            init_std=init_std,
            target_beta=target_beta,
            num_envs=num_envs,
        )
        self.history_batches = history_batches
        self.train_batch_size = self.num_envs * history_batches
        self.limits = limits
        self.weight_stepsize = float(weight_stepsize)
        self.latent_estimator = self.latent_weight_updater = None

    @classmethod
    def from_sampler(cls, original, *, history_batches=8, limits=Limits(), weight_stepsize=1e-3):
        return cls(
            original.low,
            original.high,
            num_components=original.num_components,
            init_std=original.init_std,
            target_beta=original.target_beta,
            num_envs=original.num_envs,
            history_batches=history_batches,
            limits=limits,
            weight_stepsize=weight_stepsize,
        )

    def init(self, key, nominal=None):
        base = super().init(key, nominal)
        network = self._network()
        model = network.model
        quadratic = setup_quad_regression(self.dim)
        updater, stein, more = get_ng_update_fns(
            model, quadratic, self.dim, False, True, 1.0, REGULARIZER_INITIAL
        )
        # Per-instance replacements only. Other samplers keep their own factories.
        self.gmm_network = network._replace(
            component_updater=updater,
            ng_estimator=stein,
            more_ng_estimator=more,
            weight_updater=setup_weight_update_fn(model, 1.0, True),
        )

        def latent_densities(gmm, z):
            components = model.component_log_densities(gmm, z)
            logq = jax.scipy.special.logsumexp(components + gmm.log_weights)
            return logq - log_forward_jacobian(z, self.low, self.high), components

        proxy = model._replace(log_densities_also_individual=latent_densities, inv_bijector=lambda z: z)
        self.latent_estimator = get_ng_update_fns(
            proxy, quadratic, self.dim, False, True, 1.0, REGULARIZER_INITIAL
        )[2]
        self.latent_weight_updater = setup_weight_update_fn(proxy, 1.0, True)
        size = self.train_batch_size
        history = LatentHistory(
            jnp.zeros((size, self.dim), jnp.float32),
            jnp.zeros(size, jnp.float32),
            jnp.zeros(size, jnp.float32),
            jnp.zeros(size, jnp.int32),
            jnp.asarray(0, jnp.int32),
            jnp.asarray(self.target_beta, jnp.float32),
            jnp.zeros((size, self.dim), jnp.float32),
            jnp.zeros((self.num_envs, self.dim), jnp.float32),
            jnp.zeros(self.num_envs, jnp.float32),
        )
        model_state = base.model_state._replace(
            l2_regularizers=jnp.full_like(base.model_state.l2_regularizers, REGULARIZER_INITIAL)
        )
        base = base._replace(model_state=model_state, weight_stepsize=float(self.weight_stepsize))
        return StableGMMVISamplerState(*base, history, empty_gate())

    def sample(self, state, key, num_samples):
        model = self._network().model
        gmm = state.model_state.gmm_state
        key_comp, key_draw = jax.random.split(key, 2)
        logits = jnp.where(gmm.component_mask > 0, gmm.log_weights, -jnp.inf)
        ids = jax.random.categorical(key_comp, logits, shape=(int(num_samples),)).astype(jnp.int32)
        keys = jax.random.split(key_draw, int(num_samples))

        def draw(k, component):
            normal = jax.random.normal(k, shape=(self.dim, 1))
            return (gmm.means[component][:, None] + gmm.chol_covs[component] @ normal).T[0]

        z = jax.vmap(draw)(keys, ids)
        physical = model.bijector(z)
        component = jax.vmap(model.component_log_densities, in_axes=(None, 0))(gmm, z)
        logq = jax.scipy.special.logsumexp(component + gmm.log_weights[None, :], axis=-1)
        return physical, logq - log_forward_jacobian(z, self.low, self.high), SampleTrace(ids, z, logq)

    def _append(self, state, samples, scores, trace, beta):
        h = state.history
        n = samples.shape[0]

        def prepend(new, old):
            return jnp.concatenate((new, old), axis=0)[: self.train_batch_size]

        return LatentHistory(
            prepend(samples, h.samples),
            prepend(scores, h.scores),
            prepend(trace.latent_logq, h.behavior_logpdf),
            prepend(jnp.full((n,), jnp.squeeze(state.num_updates) + 1, jnp.int32), h.write_update),
            jnp.minimum(h.count + n, self.train_batch_size),
            jnp.asarray(beta, jnp.float32),
            prepend(trace.latents, h.latents),
            trace.latents,
            trace.latent_logq,
        )

    def _gmm_update(self, state, key):
        del key  # Fixed-K adapter; no stochastic component addition/deletion.
        network, h = self._network(), state.history

        def propose(count):
            z, scores, background = h.latents[:count], h.scores[:count], h.behavior_logpdf[:count]
            model = network.model.update_stepsizes(
                state.model_state, network.component_stepsize_fn(state.model_state)
            )
            hessian, gradient = self.latent_estimator(
                model, z, background, h.beta * scores, jnp.zeros_like(z)
            )
            model = network.component_updater(model, hessian, gradient, model.stepsizes)
            return self.latent_weight_updater(model, z, background, h.beta * scores, state.weight_stepsize)

        candidate = jax.lax.cond(
            h.count == self.train_batch_size,
            lambda _: propose(self.train_batch_size),
            lambda _: propose(self.num_envs),
            None,
        )
        gmm, gate, diagnostics = gate_proposal(
            state.model_state.gmm_state, candidate.gmm_state, self.limits, return_diagnostics=True
        )
        candidate = candidate._replace(
            gmm_state=gmm, weight_history=candidate.weight_history.at[:, -1].set(jnp.exp(gmm.log_weights))
        )
        return (
            StableGMMVISamplerState(
                state.temperature,
                state.num_updates + 1,
                candidate,
                state.sample_db_state,
                state.component_adaptation_state,
                state.weight_stepsize,
                h,
                gate,
            ),
            diagnostics,
        )

    def update(self, state, samples, scores, component_ids=None, key=None, target_beta=None):
        if not isinstance(component_ids, SampleTrace):
            raise TypeError(
                "Stabilized sampler requires the generating SampleTrace; never reconstruct rounded latents"
            )
        trace = component_ids
        if samples.shape != (self.num_envs, self.dim) or trace.latents.shape != samples.shape:
            raise ValueError("Exactly one full num_envs batch is required per update")
        if key is None:
            key = jax.random.PRNGKey(0)
        beta = self.target_beta if target_beta is None else target_beta
        scores = jnp.asarray(scores, jnp.float32)
        target = jnp.asarray(beta, jnp.float32) * scores
        previous = state.model_state.gmm_state
        history = self._append(state, samples, scores, trace, beta)
        database = self._network().sample_selector.save_samples(
            state.model_state,
            state.sample_db_state,
            samples,
            target,
            jnp.zeros_like(samples),
            trace.component_ids,
        )
        state = state._replace(history=history, sample_db_state=database)
        result, transition_diagnostics = self._gmm_update(state, key)
        metrics = self._metrics(result, target, scores)
        metrics["sampler/stability/weight_stepsize"] = jnp.asarray(result.weight_stepsize, jnp.float32)
        new_weights = (
            jnp.exp(result.model_state.gmm_state.log_weights) * result.model_state.gmm_state.component_mask
        )
        old_weights = jnp.exp(previous.log_weights) * previous.component_mask
        metrics["sampler/stability/weight_delta"] = jnp.max(jnp.abs(new_weights - old_weights))
        metrics["sampler/stability/max_weight_delta_limit"] = jnp.asarray(
            self.limits.max_weight_delta, jnp.float32
        )
        metrics["sampler/stability/max_dominant_weight_limit"] = jnp.asarray(
            self.limits.max_dominant_weight, jnp.float32
        )
        h = result.history
        valid = jnp.arange(self.train_batch_size) < h.count
        count = jnp.maximum(h.count, 1)
        history_mean = jnp.sum(jnp.where(valid, h.scores, 0.0)) / count
        age = jnp.squeeze(state.num_updates) + 1 - h.write_update
        gmm = result.model_state.gmm_state
        component = jax.vmap(self._network().model.component_log_densities, in_axes=(None, 0))(
            previous, h.latents
        )
        logits = jnp.where(valid[None, :], component.T - h.behavior_logpdf[None, :], -jnp.inf)
        # Zero-support components have ESS=0, not NaN/Inf. Finite logits are never floored.
        iw = jnp.exp(masked_log_softmax(logits, axis=-1))
        squared = jnp.sum(jnp.square(iw), axis=-1)
        ess = jnp.where(squared > 0, 1 / jnp.maximum(squared, jnp.finfo(jnp.float32).tiny), 0.0)
        weights = jnp.exp(gmm.log_weights) * gmm.component_mask
        categorical_entropy = -jnp.sum(
            jnp.where(
                weights > 0.0, weights * jnp.log(jnp.maximum(weights, jnp.finfo(weights.dtype).tiny)), 0.0
            )
        )
        top_two_weight = jnp.sum(jax.lax.top_k(weights, min(2, self.num_components))[0])
        y = (h.samples - self.low) / (self.high - self.low)
        order = jnp.lexsort(tuple(h.samples[:, i] for i in range(self.dim)) + ((~valid).astype(jnp.int32),))
        sorted_samples = h.samples[order]
        different = jnp.concatenate(
            (jnp.ones(1, jnp.bool_), jnp.any(sorted_samples[1:] != sorted_samples[:-1], axis=-1))
        )
        unique = jnp.sum(different & (jnp.arange(self.train_batch_size) < h.count))
        mean = jnp.sum(jnp.where(valid[:, None], y, 0.0), axis=0) / count
        variance = jnp.sum(jnp.where(valid[:, None], jnp.square(y - mean), 0.0), axis=0) / count
        used = jnp.where(h.count == self.train_batch_size, self.train_batch_size, self.num_envs)
        metrics.update(
            {
                "sampler/regularizer_min": jnp.min(result.model_state.l2_regularizers),
                "sampler/regularizer_max": jnp.max(result.model_state.l2_regularizers),
                "sampler/component_update_success_fraction": jnp.mean(
                    (result.model_state.last_log_etas >= 0).astype(jnp.float32)
                ),
                "sampler/train_batch_size": used,
                "sampler/train_batch_size_target": jnp.asarray(self.train_batch_size),
                "sampler/train_current_samples": jnp.asarray(self.num_envs),
                "sampler/train_history_samples": used - self.num_envs,
                "sampler/history_available_samples": h.count,
                "sampler/history_batch_active": (h.count == self.train_batch_size).astype(jnp.float32),
                "sampler/history_oldest_update_age": jnp.max(jnp.where(valid, age, 0)),
                "sampler/history_score_mean": history_mean,
                "sampler/history_target_logpdf_mean": h.beta * history_mean,
                "sampler/history_target_beta_applied": h.beta,
                "sampler/history_component_iw_ess_min": jnp.min(ess),
                "sampler/history_component_iw_ess_mean": jnp.mean(ess),
                "sampler/history_component_iw_ess_mixture_weighted": jnp.sum(
                    jnp.exp(previous.log_weights) * ess
                ),
                "sampler/stability/joint_kl_limit": jnp.asarray(self.limits.joint),
                "sampler/stability/component_kl_limit": jnp.asarray(self.limits.component),
                f"sampler/stability/transition_implementation_v{TRANSITION_IMPLEMENTATION.rsplit('_v', 1)[-1]}": jnp.asarray(
                    1.0, jnp.float32
                ),
                **{f"sampler/stability/{name}": value for name, value in zip(Gate._fields, result.gate)},
                **{
                    f"sampler/stability/{name}": value
                    for name, value in zip(GateDiagnostics._fields, transition_diagnostics)
                },
                "sampler/stability/history_unique_domains": unique,
                "sampler/stability/domain_normalized_std_min": jnp.min(jnp.sqrt(variance)),
                "sampler/stability/domain_normalized_std_mean": jnp.mean(jnp.sqrt(variance)),
                "sampler/stability/dominant_weight": jnp.max(weights),
                "sampler/stability/top_two_weight": top_two_weight,
                "sampler/stability/categorical_entropy": categorical_entropy,
                "sampler/stability/effective_components": jnp.exp(categorical_entropy),
                "sampler/stability/weighted_component_success": jnp.sum(
                    weights * (result.model_state.last_log_etas >= 0)
                ),
                "sampler/stability/weighted_latent_mean_absmax": jnp.sum(
                    weights * jnp.max(jnp.abs(gmm.means), axis=-1)
                ),
                "sampler/stability/original_latents": jnp.asarray(1.0),
            }
        )
        return GMMVISamplerUpdate(result, metrics)
