"""Analytic joint-KL gate. No finite-logit, score, or latent clipping.

Matching component IDs give a joint (component, latent) distribution. Its KL
upper-bounds mixture KL, and hence physical-domain KL under the fixed bijector.
Both directions are checked. Every component also has its own KL cap, so a
near-zero mixture weight cannot hide an arbitrarily large Gaussian move.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

TRANSITION_IMPLEMENTATION = "split_weight_capped_simplex_qr_v3"


def interpolate_cholesky(old_chol, new_chol, fraction):
    """Factor (1-t) L_old L_old.T + t L_new L_new.T without forming a Gram.

    QR of [sqrt(1-t)*L_old, sqrt(t)*L_new].T gives R.T as a lower
    factor; column signs make its diagonal positive. Forming the covariance
    first can lose small eigenvalues in float32 and stall backtracking even
    as t approaches zero. Exact endpoint factors are retained.
    """
    t = jnp.asarray(fraction, dtype=old_chol.dtype)
    if t.ndim:
        while t.ndim < old_chol.ndim - 2:
            t = t[..., None]
        t = t[..., None, None]
    factors = jnp.concatenate((jnp.sqrt(1 - t) * old_chol, jnp.sqrt(t) * new_chol), axis=-1)
    _, upper = jnp.linalg.qr(jnp.swapaxes(factors, -1, -2), mode="reduced")
    diagonal = jnp.diagonal(upper, axis1=-2, axis2=-1)
    signs = jnp.where(diagonal < 0, -jnp.ones_like(diagonal), jnp.ones_like(diagonal))
    result = jnp.swapaxes(upper, -1, -2) * signs[..., None, :]
    return jnp.where(t == 0, old_chol, jnp.where(t == 1, new_chol, result))


class Limits(NamedTuple):
    joint: float = 0.01
    component: float = 0.05
    max_backtracks: int = 24
    # KL can be small while a low-entropy categorical distribution still moves
    # a large amount of mass onto one component. Bound the per-update L-infinity
    # movement in probabilities as a separate trust-region constraint.
    max_weight_delta: float = 0.001
    # Bound cumulative concentration as well: a tiny delta cap alone can still
    # move mass onto one component over many updates.
    max_dominant_weight: float = 0.20


class Gate(NamedTuple):
    proposed_forward: object
    proposed_reverse: object
    proposed_component: object
    forward: object
    reverse: object
    component: object
    fraction: object
    backtracks: object
    rejected: object
    proposal_finite: object


class GateDiagnostics(NamedTuple):
    weight_fraction: object
    gaussian_fraction: object
    weight_backtracks: object
    gaussian_backtracks: object
    weight_cap_projection: object
    weight_cap_applied_delta: object
    weight_dominant_limit: object
    weight_rejected: object
    gaussian_rejected: object
    gaussian_component_fraction_min: object
    gaussian_component_fraction_mean: object


def gaussian_kl(a_mean, a_chol, b_mean, b_chol):
    """KL(a || b), with triangular solves rather than covariance inverses."""
    transform = jax.scipy.linalg.solve_triangular(b_chol, a_chol, lower=True)
    delta = jax.scipy.linalg.solve_triangular(b_chol, a_mean - b_mean, lower=True)
    determinant = 2 * (jnp.log(jnp.diag(b_chol)).sum() - jnp.log(jnp.diag(a_chol)).sum())
    return jnp.maximum(
        0.0, 0.5 * (jnp.square(transform).sum() + jnp.square(delta).sum() - a_mean.shape[-1] + determinant)
    )


def distances(a, b):
    forward, reverse = component_distances(a, b)
    active = a.component_mask > 0
    log_a = jnp.where(active, a.log_weights, 0.0)
    log_b = jnp.where(active, b.log_weights, 0.0)
    wa, wb = jnp.where(active, jnp.exp(log_a), 0.0), jnp.where(active, jnp.exp(log_b), 0.0)
    joint_forward = jnp.maximum(0.0, jnp.sum(wa * (log_a - log_b + forward)))
    joint_reverse = jnp.maximum(0.0, jnp.sum(wb * (log_b - log_a + reverse)))
    component = jnp.max(jnp.where(active, jnp.maximum(forward, reverse), 0.0))
    return joint_forward, joint_reverse, component


def component_distances(a, b):
    forward = jax.vmap(gaussian_kl)(a.means, a.chol_covs, b.means, b.chol_covs)
    reverse = jax.vmap(gaussian_kl)(b.means, b.chol_covs, a.means, a.chol_covs)
    return forward, reverse


def finite_model(g):
    active = g.component_mask > 0
    return (
        jnp.all(jnp.where(active, jnp.isfinite(g.log_weights), True))
        & jnp.all(jnp.isfinite(g.means))
        & jnp.all(jnp.isfinite(g.chol_covs))
        & jnp.all(jnp.diagonal(g.chol_covs, axis1=-2, axis2=-1) > 0)
    )


def empty_gate():
    z = jnp.asarray(0.0, jnp.float32)
    i = jnp.asarray(0, jnp.int32)
    return Gate(z, z, z, z, z, z, z, i, z, z + 1)


def _max_weight_delta(a, b):
    active = a.component_mask > 0
    log_a = jnp.where(active, a.log_weights, 0.0)
    log_b = jnp.where(active, b.log_weights, 0.0)
    wa = jnp.where(active, jnp.exp(log_a), 0.0)
    wb = jnp.where(active, jnp.exp(log_b), 0.0)
    return jnp.max(jnp.where(active, jnp.abs(wa - wb), 0.0))


def _dominant_weight(g):
    active = g.component_mask > 0
    weights = jnp.where(active, jnp.exp(jnp.where(active, g.log_weights, 0.0)), 0.0)
    return jnp.max(weights)


def _effective_dominant_cap(component_mask, requested_cap):
    active_count = jnp.maximum(jnp.sum(component_mask > 0), 1)
    feasible = jnp.asarray(requested_cap) * active_count >= 1.0
    # An infeasible ceiling is disabled, not silently turned into a forced
    # uniform distribution. The effective value is reported in Gate metrics.
    return jnp.where(feasible, requested_cap, 1.0)


def _project_capped_simplex(log_weights, component_mask, cap):
    """Euclidean-project mixture probabilities onto a capped simplex.

    Bisection solves sum(clip(p - threshold, 0, cap)) = 1. Unlike scaling
    logits, the line from the old distribution to this endpoint stays inside
    the cap whenever its old endpoint is feasible, and supports recovery from
    an already-over-cap state. A tiny positive floor keeps active log weights
    finite; normalization is downward from a feasible (sum >= 1) bisection
    endpoint, so it cannot violate the cap.
    """
    active = component_mask > 0
    effective_cap = jnp.asarray(cap, log_weights.dtype)
    normalized = jax.nn.log_softmax(jnp.where(active, log_weights, -jnp.inf))
    probabilities = jnp.where(active, jnp.exp(normalized), 0.0)

    def project(_):
        def bisect(_, bounds):
            lower, upper = bounds
            threshold = 0.5 * (lower + upper)
            total = jnp.sum(jnp.where(active, jnp.clip(probabilities - threshold, 0.0, effective_cap), 0.0))
            return jnp.where(total >= 1.0, threshold, lower), jnp.where(total < 1.0, threshold, upper)

        lower, _ = jax.lax.fori_loop(
            0, 48, bisect, (jnp.asarray(-1.0, log_weights.dtype), jnp.asarray(1.0, log_weights.dtype))
        )
        projected = jnp.where(active, jnp.clip(probabilities - lower, 0.0, effective_cap), 0.0)
        projected = jnp.where(active, jnp.maximum(projected, jnp.finfo(log_weights.dtype).tiny), 0.0)
        projected = projected / jnp.sum(projected)
        return jnp.where(active, jnp.log(projected), -jnp.inf)

    # 1.0 is the explicit ablation switch; do not project in that case.
    return jax.lax.cond(effective_cap >= 1.0, lambda _: normalized, project, operand=None)


def gate_proposal(old, proposed, limits=Limits(), *, return_diagnostics=False):
    """Gate categorical and Gaussian motion independently against shared KL.

    Categorical probabilities are projected onto the capped simplex, then
    interpolated in probability space. Gaussian moments have a separate
    backtracking fraction: an active concentration ceiling can limit mixture
    weights without freezing useful Gaussian-component adaptation. The weight
    stage reserves half of the joint-KL budget for the Gaussian stage.
    """
    finite = finite_model(proposed) & jnp.all(old.component_mask == proposed.component_mask)
    candidate = jax.lax.cond(finite, lambda _: proposed, lambda _: old, operand=None)
    before = distances(old, candidate)

    active = old.component_mask > 0
    requested_cap = getattr(limits, "max_dominant_weight", 1.0)
    max_weight_delta = getattr(limits, "max_weight_delta", 1.0)
    effective_cap = _effective_dominant_cap(old.component_mask, requested_cap)
    target_log_weights = _project_capped_simplex(candidate.log_weights, old.component_mask, effective_cap)
    target_probabilities = jnp.where(active, jnp.exp(target_log_weights), 0.0)
    raw_probabilities = jnp.where(
        active, jnp.exp(jax.nn.log_softmax(jnp.where(active, candidate.log_weights, -jnp.inf))), 0.0
    )
    projection_delta = jnp.max(jnp.abs(target_probabilities - raw_probabilities))
    old_dominant = _dominant_weight(old)
    allowed_dominant = jnp.maximum(jnp.asarray(effective_cap), old_dominant)
    # Probability-space interpolation makes concentration feasible throughout
    # the path, including monotonic recovery when the old sampler is over cap.
    target_log_weights = jnp.where(active, target_log_weights, -jnp.inf)

    def weight_at(t):
        log_t = jnp.log(t)
        log_one_minus_t = jnp.log1p(-t)
        mixed = jnp.logaddexp(old.log_weights + log_one_minus_t, target_log_weights + log_t)
        mixed = jnp.where(active, mixed, -jnp.inf)
        normalized = jax.nn.log_softmax(mixed)
        return jnp.where(t == 0.0, old.log_weights, jnp.where(t == 1.0, target_log_weights, normalized))

    def weight_model(t):
        return old._replace(log_weights=weight_at(t))

    def weight_allowed(g):
        f, r, _ = distances(old, g)
        return (
            jnp.isfinite(f)
            & jnp.isfinite(r)
            & (f <= 0.5 * limits.joint)
            & (r <= 0.5 * limits.joint)
            & (_max_weight_delta(old, g) <= max_weight_delta)
            & (_dominant_weight(g) <= allowed_dominant + 1e-7)
        )

    initial_weight_fraction = jnp.asarray(1.0, jnp.float32)
    initial_weight_model = weight_model(initial_weight_fraction)

    def weight_condition(carry):
        attempt, _, g = carry
        return (attempt < limits.max_backtracks) & ~weight_allowed(g)

    def weight_body(carry):
        attempt, fraction, _ = carry
        fraction *= 0.5
        return attempt + 1, fraction, weight_model(fraction)

    weight_attempt, weight_fraction, weight_result = jax.lax.while_loop(
        weight_condition,
        weight_body,
        (jnp.asarray(0, jnp.int32), initial_weight_fraction, initial_weight_model),
    )
    weight_ok = finite & weight_allowed(weight_result)
    weight_result = jax.lax.cond(weight_ok, lambda _: weight_result, lambda _: old, operand=None)
    weight_fraction = jnp.where(weight_ok, weight_fraction, 0.0)

    def gaussian_at(component_fractions, global_fraction):
        fractions = component_fractions * global_fraction
        means = old.means + fractions[:, None] * (candidate.means - old.means)
        chols = interpolate_cholesky(old.chol_covs, candidate.chol_covs, fractions)
        means = jnp.where(active[:, None], means, old.means)
        chols = jnp.where(active[:, None, None], chols, old.chol_covs)
        return old._replace(log_weights=weight_result.log_weights, means=means, chol_covs=chols)

    def component_violations(g):
        forward_component, reverse_component = component_distances(old, g)
        invalid = (
            ~jnp.isfinite(forward_component)
            | ~jnp.isfinite(reverse_component)
            | (forward_component > limits.component)
            | (reverse_component > limits.component)
        )
        return active & invalid

    initial_component_fractions = jnp.ones_like(old.log_weights)
    initial_gaussian_model = gaussian_at(initial_component_fractions, jnp.asarray(1.0, jnp.float32))

    def component_condition(carry):
        attempt, _, g = carry
        return (attempt < limits.max_backtracks) & jnp.any(component_violations(g))

    def component_body(carry):
        attempt, fractions, g = carry
        violations = component_violations(g)
        fractions = jnp.where(violations, fractions * 0.5, fractions)
        return attempt + 1, fractions, gaussian_at(fractions, jnp.asarray(1.0, jnp.float32))

    component_attempt, component_fractions, component_model = jax.lax.while_loop(
        component_condition,
        component_body,
        (jnp.asarray(0, jnp.int32), initial_component_fractions, initial_gaussian_model),
    )
    component_fractions = jnp.where(component_violations(component_model), 0.0, component_fractions)

    def gaussian_allowed(g):
        f, r, _ = distances(old, g)
        return (
            jnp.isfinite(f)
            & jnp.isfinite(r)
            & (f <= limits.joint)
            & (r <= limits.joint)
            & ~jnp.any(component_violations(g))
        )

    initial_gaussian_fraction = jnp.asarray(1.0, jnp.float32)
    initial_gaussian_model = gaussian_at(component_fractions, initial_gaussian_fraction)

    def gaussian_condition(carry):
        attempt, _, g = carry
        return (attempt < limits.max_backtracks) & ~gaussian_allowed(g)

    def gaussian_body(carry):
        attempt, fraction, _ = carry
        fraction *= 0.5
        return attempt + 1, fraction, gaussian_at(component_fractions, fraction)

    gaussian_attempt, gaussian_fraction, gaussian_result = jax.lax.while_loop(
        gaussian_condition,
        gaussian_body,
        (jnp.asarray(0, jnp.int32), initial_gaussian_fraction, initial_gaussian_model),
    )
    gaussian_ok = finite & gaussian_allowed(gaussian_result)
    gaussian_result = jax.lax.cond(gaussian_ok, lambda _: gaussian_result, lambda _: old, operand=None)
    gaussian_fraction = jnp.where(gaussian_ok, gaussian_fraction, 0.0)
    effective_component_fractions = component_fractions * gaussian_fraction
    effective_component_fractions = jnp.where(active, effective_component_fractions, 1.0)

    result = old._replace(
        log_weights=weight_result.log_weights,
        means=gaussian_result.means,
        chol_covs=gaussian_result.chol_covs,
    )
    old_probabilities = jnp.where(active, jnp.exp(old.log_weights), 0.0)
    final_probabilities = jnp.where(active, jnp.exp(result.log_weights), 0.0)
    accepted_weight_probabilities = jnp.where(active, jnp.exp(weight_result.log_weights), 0.0)
    uncapped_accepted_probabilities = (
        old_probabilities * (1.0 - weight_fraction) + raw_probabilities * weight_fraction
    )
    applied_cap_delta = jnp.max(jnp.abs(accepted_weight_probabilities - uncapped_accepted_probabilities))
    applied_cap_delta = jnp.where(effective_cap >= 1.0, 0.0, applied_cap_delta)
    weight_requested = jnp.max(jnp.abs(target_probabilities - old_probabilities)) > 1e-7
    weight_applied = jnp.max(jnp.abs(final_probabilities - old_probabilities)) > 1e-7
    gaussian_requested = jnp.any(candidate.means != old.means) | jnp.any(candidate.chol_covs != old.chol_covs)
    gaussian_applied = jnp.any(gaussian_result.means != old.means) | jnp.any(
        gaussian_result.chol_covs != old.chol_covs
    )
    moved = (
        jnp.any(result.log_weights != old.log_weights)
        | jnp.any(result.means != old.means)
        | jnp.any(result.chol_covs != old.chol_covs)
    )
    accepted = finite & moved
    after = distances(old, result)
    # Metrics remain JSON-finite even for a nonfinite proposed diagnostic.
    safe = lambda x: jnp.nan_to_num(x, nan=jnp.finfo(jnp.float32).max, posinf=jnp.finfo(jnp.float32).max)
    # Preserve the serialized ten-field Gate layout. `fraction` now means the
    # global Gaussian fraction and `backtracks` sums three independent loops;
    # split weight/per-component fractions live in GateDiagnostics. Consumers
    # must use the transition implementation metric across versions.
    record = Gate(
        *(safe(x) for x in before),
        *after,
        gaussian_fraction,
        weight_attempt + component_attempt + gaussian_attempt,
        (~accepted).astype(jnp.float32),
        finite.astype(jnp.float32),
    )
    diagnostics = GateDiagnostics(
        weight_fraction,
        gaussian_fraction,
        weight_attempt,
        component_attempt + gaussian_attempt,
        safe(projection_delta),
        safe(applied_cap_delta),
        safe(effective_cap),
        (weight_requested & ~weight_applied).astype(jnp.float32),
        (gaussian_requested & ~gaussian_applied).astype(jnp.float32),
        safe(jnp.min(jnp.where(active, effective_component_fractions, jnp.inf))),
        safe(
            jnp.sum(jnp.where(active, effective_component_fractions, 0.0)) / jnp.maximum(jnp.sum(active), 1)
        ),
    )
    if return_diagnostics:
        return result, record, diagnostics
    return result, record


def log_forward_jacobian(z, low, high):
    """log|dx/dz| for x=center+half_range*tanh(z), evaluated at original z."""
    return jnp.sum(jnp.log((high - low) / 2.0) + 2 * (jnp.log(2.0) - z - jax.nn.softplus(-2 * z)), axis=-1)
