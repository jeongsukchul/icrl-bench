"""Task-sensitive RMA adaptation through a frozen Gaussian teacher motor."""

import jax
import jax.numpy as jnp


def actor_distillation_metrics(policy, frozen_teacher, current, predicted_latent, target_latent, target_mean):
    """Exact Gaussian actor KL when teacher/student share the frozen log std.

    Only the adaptation output is differentiable. The same motor supplies both
    action covariances, so KL reduces to a variance-weighted mean difference.
    The common bijective tanh transform preserves this distributional KL.
    Latent MSE is a diagnostic, not an additional weighted objective.
    """
    frozen_teacher = jax.tree_util.tree_map(jax.lax.stop_gradient, frozen_teacher)
    target_latent = jax.lax.stop_gradient(target_latent)
    target_mean = jax.lax.stop_gradient(target_mean)
    mean, log_std = policy.apply(frozen_teacher, current, predicted_latent, method=policy.act_with_latent)
    standardized = (mean - target_mean) * jnp.exp(-jax.lax.stop_gradient(log_std))
    return dict(
        actor_KL=jnp.mean(0.5 * jnp.sum(jnp.square(standardized), axis=-1)),
        latent_MSE=jnp.mean(jnp.square(predicted_latent - target_latent)),
        action_MSE=jnp.mean(jnp.square(jnp.tanh(mean) - jnp.tanh(target_mean))),
        latent_outside_teacher_range_fraction=jnp.mean((jnp.abs(predicted_latent) > 1.0).astype(jnp.float32)),
    )
