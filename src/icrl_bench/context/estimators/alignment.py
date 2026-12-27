"""Training-only alignment of causal history features with one frozen label per task."""
import jax
import jax.numpy as jnp
import optax


def unit(x):
    return x * jax.lax.rsqrt(jnp.maximum(jnp.sum(x * x, axis=-1, keepdims=True), 1e-12))


def history_alignment(projected, labels, valid, *, kind, temperature):
    """Each row is a different layout. Other timesteps are never negatives."""
    if kind not in ("cosine", "infonce") or temperature <= 0:
        raise ValueError("Expected cosine or infonce with positive temperature")
    if labels.shape != (len(valid), projected.shape[-1]) or projected.shape[:2] != valid.shape:
        raise ValueError("Expected [tasks,time,features] and [tasks,features] labels")
    # Only t=0 has no history. Soft resets retain the history.
    mask = valid & (jnp.arange(valid.shape[1]) > 0)
    active = mask.any(axis=1)
    projected = jnp.where(mask[..., None], projected, 0.)
    target = unit(jax.lax.stop_gradient(jnp.where(active[:, None], labels, 0.)))
    score = jnp.einsum("btd,nd->btn", unit(projected), target)
    score = jnp.where(active[None, None, :], score, -1e4)
    indices = jnp.broadcast_to(jnp.arange(len(valid))[:, None], valid.shape)
    pos = jnp.take_along_axis(score, indices[..., None], axis=-1)[..., 0]

    def mean(x):
        per_layout = jnp.where(mask, x, 0.).sum(1) / jnp.maximum(mask.sum(1), 1)
        return per_layout.sum() / jnp.maximum(active.sum(), 1)

    if kind == "cosine":
        aux = mean(1. - pos)
    else:
        # Scale CE to match the coefficient on the positive cosine.
        aux = temperature * mean(optax.softmax_cross_entropy_with_integer_labels(
            score / temperature, indices))
    probability = jnp.exp(pos / temperature - jax.nn.logsumexp(score / temperature, axis=-1))
    return aux, dict(positive_probability=mean(probability), positive_cosine=mean(pos), batch_top1=mean(score.argmax(-1) == indices),
                     active_layouts=active.sum().astype(jnp.float32))
