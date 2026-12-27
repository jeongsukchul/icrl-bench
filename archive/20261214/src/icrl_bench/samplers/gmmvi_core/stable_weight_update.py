import chex
import jax
import jax.numpy as jnp

from icrl_bench.samplers.gmmvi_core.gmm_setup import GMMWrapper, GMMWrapperState
from icrl_bench.samplers.gmmvi_core.stable_numerics import masked_log_softmax
from icrl_bench.samplers.gmmvi_core.utils import reduce_weighted_logsumexp


def setup_weight_update_fn(gmm_wrapper: GMMWrapper, TEMPERATURE, USE_SELF_NORMALIZED_IMPORTANCE_WEIGHTS):
    def _safe_log_softmax(logits, axis=-1):
        return masked_log_softmax(logits, axis=axis)

    # gmm_wrapper.log_densities_also_individual gmm_wrapper.store_rewards
    def _update_weights_from_expected_log_ratios(
        gmm_wrapper_state: GMMWrapperState, expected_log_ratios: chex.Array, stepsize: jnp.float32
    ):
        def true_fn(gmm_wrapper_state, stepsize, expected_log_ratios):
            unnormalized_weights = (
                gmm_wrapper_state.gmm_state.log_weights + stepsize / TEMPERATURE * expected_log_ratios
            )
            new_log_probs = _safe_log_softmax(unnormalized_weights)

            active = gmm_wrapper_state.gmm_state.component_mask > 0
            finite_update = jnp.all(jnp.where(active, jnp.isfinite(unnormalized_weights), True))
            finite_result = jnp.all(jnp.where(active, jnp.isfinite(new_log_probs), True))
            # Nonfinite proposals do not poison the persistent mixture. Do not
            # clip finite logits or give arbitrary mass to invalid components.
            return jax.lax.cond(
                finite_update & finite_result,
                lambda _: gmm_wrapper.replace_weights(gmm_wrapper_state, new_log_probs),
                lambda _: gmm_wrapper_state,
                operand=None,
            )

        return jax.lax.cond(
            gmm_wrapper_state.gmm_state.num_components > 1,
            true_fn,
            lambda gmm_wrapper_state, stepsize, expected_log_ratios: gmm_wrapper_state,
            gmm_wrapper_state,
            stepsize,
            expected_log_ratios,
        )

    @jax.jit
    def get_expected_log_ratios_and_update(
        gmm_wrapper_state: GMMWrapperState, samples, background_mixture_densities, target_lnpdfs, stepsize
    ):
        model_densities, component_log_densities = jax.vmap(
            gmm_wrapper.log_densities_also_individual, in_axes=(None, 0)
        )(gmm_wrapper_state.gmm_state, samples)
        component_log_densities = jnp.transpose(component_log_densities)
        log_ratios = target_lnpdfs - TEMPERATURE * model_densities
        mask = jnp.isfinite(log_ratios)  # [batch_size]
        log_ratios = jnp.where(mask, log_ratios, 0.0)  # prevent inf * 0 = nan
        if USE_SELF_NORMALIZED_IMPORTANCE_WEIGHTS:
            log_weights = _safe_log_softmax(
                component_log_densities - background_mixture_densities, axis=1
            )  # [# of Components, Batch_size]
            importance_weights = jnp.exp(log_weights)  # [# of Components, Batch_size]
            importance_weights = mask[None, :] * importance_weights
            expected_log_ratios = jnp.dot(importance_weights, log_ratios)  # [# of Components]
        else:
            n = jnp.array(jnp.shape(samples)[0], jnp.float32)
            log_importance_weights = component_log_densities - background_mixture_densities
            lswe, signs = reduce_weighted_logsumexp(
                log_importance_weights + jnp.log(jnp.abs(log_ratios)),
                w=jnp.sign(log_ratios),
                axis=1,
                return_sign=True,
            )
            expected_log_ratios = 1 / n * signs * jnp.exp(lswe)
        component_rewards = TEMPERATURE * gmm_wrapper_state.gmm_state.log_weights + expected_log_ratios
        gmm_wrapper_state = gmm_wrapper.store_rewards(gmm_wrapper_state, component_rewards)
        gmm_wrapper_state = _update_weights_from_expected_log_ratios(
            gmm_wrapper_state, expected_log_ratios, stepsize
        )
        return gmm_wrapper_state
        # return gmm_wrapper_state, expected_log_ratios

    return get_expected_log_ratios_and_update
