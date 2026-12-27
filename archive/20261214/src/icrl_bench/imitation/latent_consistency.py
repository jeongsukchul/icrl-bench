"""Causal posterior consistency and a frozen-policy regularizer.

Both objectives operate on public replay features and inferred context. No
privileged task labels are needed by either one (the original supervised FM
objective remains separate).
"""
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp


def interval_consistency(estimates, evidence, valid, *, temperature=.02, tolerance=.01,
                         reduction="particle"):
    """Negative log soft probability mass consistent with observed feedback.

    The velocity-task evidence layout is [L,U,counts,seen_safe,seen_hit,...].
    Evidence is from *before* the scored action. An unobserved side of the
    interval contributes no likelihood factor; contradictory bounds are
    ignored rather than treated as a target. The computation is in log space
    and averages only legitimate prefixes.

    estimates: [..., particles] in decoded, physical multiplier coordinates
    evidence: [..., 8] causal evidence features
    valid: [...] valid replay prefixes
    """
    if temperature <= 0. or tolerance < 0.:
        raise ValueError("Positive interval temperature and nonnegative tolerance required")
    lower, upper = evidence[..., 0], evidence[..., 1]
    safe, hit = evidence[..., 4] > 0., evidence[..., 5] > 0.
    both = safe & hit
    valid = jnp.asarray(valid, bool)
    consistent = ~both | (upper > lower)
    observed = valid & (safe | hit) & consistent
    log_safe = jax.nn.log_sigmoid((estimates - lower[..., None] + tolerance) / temperature)
    log_hit = jax.nn.log_sigmoid((upper[..., None] - estimates + tolerance) / temperature)
    log_weight = (jnp.where(safe[..., None], log_safe, 0.)
                  + jnp.where(hit[..., None], log_hit, 0.))
    log_mass = logsumexp(log_weight, axis=-1) - jnp.log(estimates.shape[-1])
    count = jnp.maximum(observed.sum(), 1)
    if reduction == "particle":
        # A known threshold rule applies to EVERY particle, not merely one
        # mode. Keep the mixture mass as a diagnostic rather than the loss.
        log_probability = log_weight.mean(-1)
    elif reduction == "mixture":
        log_probability = log_mass
    else:
        raise ValueError("Unknown interval consistency reduction")
    loss = -jnp.where(observed, log_probability, 0.).sum() / count
    compatible = ((~safe[..., None] | (estimates >= lower[..., None] - tolerance))
                  & (~hit[..., None] | (estimates < upper[..., None] + tolerance)))
    return loss, dict(
        consistency_nll=loss,
        consistency_soft_mass=jnp.where(observed, jnp.exp(log_mass), 0.).sum() / count,
        consistency_candidate_fraction=jnp.where(observed, compatible.mean(-1), 0.).sum() / count,
        consistency_any_candidate=jnp.where(observed, compatible.any(-1), False).sum() / count,
        consistency_observed_fraction=observed.sum() / jnp.maximum(valid.sum(), 1),
    )


def gaussian_teacher_kl(student, reference, valid, count):
    """KL(Student || frozen Teacher), mean per action coordinate and head.

    Student has [..., gamma, action] Gaussian parameters; reference has
    [..., action]. Both policies use the same tanh transform, so the
    pre-transform Gaussian KL is also the distribution KL after tanh.
    Divide by the *global* batch valid count to preserve microbatch semantics.
    """
    mean, log_std = student
    teacher_mean, teacher_log_std = jax.tree.map(jax.lax.stop_gradient, reference)
    dm = mean - teacher_mean[..., None, :]
    ds = log_std - teacher_log_std[..., None, :]
    # expm1 gives an accurate zero KL and gradient at the Teacher.
    kl = (.5 * jnp.expm1(2. * ds) - ds
          + .5 * jnp.square(dm * jnp.exp(-teacher_log_std[..., None, :])))
    return jnp.where(valid[..., None, None], kl, 0.).sum() / (
        jnp.maximum(count, 1) * mean.shape[-2] * mean.shape[-1])
