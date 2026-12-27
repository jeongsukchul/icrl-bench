"""Pure ID and pure OOD physical-domain scenarios with matched reset randomness.

ID is the original uniform training-range box. OOD is uniform in the expanded
box conditional on at least one coordinate outside the training-range box.
Every scheduled domain segment has the requested membership. These cohorts
are not retrospectively selected from switching mixed-domain episodes.
"""

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import to_bytes


def reject_interior(first, draw, key, *, tolerance=1e-5):
    """Accept whole parameter vectors, preserving the uniform shell density."""
    value = jnp.asarray(first)
    for attempt in range(1024):
        bad = ~jnp.any(jnp.abs(value) > 1 + tolerance, axis=-1)
        if not bool(jnp.any(bad)):
            return value, attempt
        candidate = draw(jax.random.fold_in(key, attempt + 1))
        assert candidate.shape == value.shape
        value = jnp.where(bad[..., None], candidate, value)
    raise RuntimeError("OOD rejection failed; do not substitute an invalid domain")


def scenario_keys(seed):
    return jax.random.split(jax.random.PRNGKey(9300000 + 10 * seed + 1), 8)


def make(env, seed, cohort, *, worlds=128, tiny=False):
    assert cohort in ("ID", "OOD")
    keys = scenario_keys(seed)
    base = jnp.stack([env.sample_uniform_params(key) for key in keys[:3]])
    assert base.shape == (3, worlds, 8)
    low, high = env.domain_spec.low, env.domain_spec.high
    nominal = env.domain_spec.nominal_vector
    attempts = []
    if cohort == "ID":
        # Preserve unconditional original ID draws exactly. In particular, do
        # not condition these draws on whether the paired OOD first draw won.
        sequence = base
    else:
        segments = []
        for segment, key in enumerate(keys[:3]):
            first = nominal + 1.4 * (base[segment] - nominal)

            def normalize(p):
                return 2 * (p - low) / (high - low) - 1

            # Use normalized joint vectors for rejection, then keep the exact
            # physical first-draw bits for accepted worlds.
            normalized = normalize(first)
            candidates = []

            def draw(k):
                physical = nominal + 1.4 * (env.sample_uniform_params(k) - nominal)
                candidates.append(physical)
                return normalize(physical)

            accepted, count = reject_interior(normalized, draw, jax.random.fold_in(key, 161930))
            physical = first
            # Reproduce the same accept/reject masks without a physical
            # normalization round trip, preserving accepted original bits.
            for candidate in candidates:
                bad = ~jnp.any(jnp.abs(normalize(physical)) > 1 + 1e-5, -1)
                physical = jnp.where(bad[:, None], candidate, physical)
            np.testing.assert_array_equal(normalize(physical), accepted)
            segments.append(physical)
            attempts.append(count)
        sequence = jnp.stack(segments)
    normalized = env.normalize_parameters(sequence)
    outside = jnp.any(jnp.abs(normalized) > 1 + 1e-5, -1)
    assert bool(jnp.all(outside if cohort == "OOD" else ~outside))
    assert bool(jnp.all(jnp.abs(normalized) <= (1.4 if cohort == "OOD" else 1.0) + 1e-5))
    if tiny:
        times = jnp.broadcast_to(jnp.asarray([1, 3])[:, None], (2, worlds))
    else:
        times = jnp.stack(
            [
                jax.random.randint(keys[6], (worlds,), 1537, 2560),
                jax.random.randint(keys[7], (worlds,), 3585, 4608),
            ]
        )
    shared = env.reset(keys[3], base[0])
    initial = shared if cohort == "ID" else env.with_dynamics_params(shared, sequence[0])
    for a, b in zip(
        jax.tree_util.tree_leaves(shared.env_state), jax.tree_util.tree_leaves(initial.env_state)
    ):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(initial.adaptation_history, shared.adaptation_history)
    np.testing.assert_array_equal(initial.previous_action, shared.previous_action)
    np.testing.assert_array_equal(initial.dynamics_params, sequence[0])
    identity = hashlib.sha256(
        np.asarray(sequence).tobytes() + np.asarray(times).tobytes() + np.asarray(keys[3]).tobytes()
    ).hexdigest()
    reset_identity = hashlib.sha256(to_bytes(shared.env_state)).hexdigest()
    metadata = dict(
        cohort=cohort,
        scheduled_segments=3 * worlds,
        scheduled_OOD_segments=int(outside.sum()),
        all_scheduled_segments_in_requested_cohort=True,
        reset_state_identity=reset_identity,
        rejection_rounds=attempts,
        density="Uniform original training-range box"
        if cohort == "ID"
        else "Uniform expanded1.4 box conditional on outside original box",
        OOD_definition="Any one of eight actual physical parameters outside the frozen training box",
    )
    return initial, sequence, times, keys, identity, metadata
