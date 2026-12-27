"""Periodic point-mass reference profile; it is not a policy safety certificate."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpeedEnvelope:
    speed: np.ndarray
    acceleration: np.ndarray
    lateral_acceleration: np.ndarray
    passes: int


def closed_speed_envelope(
    curvature, lengths, *, speed_cap=6.0, lateral_limit=2.0, acceleration_limit=2.0, braking_limit=2.0
):
    """Enforce a periodic v² envelope and constant acceleration/braking bounds.

    lengths[i] is the length of edge i -> (i+1)%N. Neighbor maximum absolute
    curvature makes BOTH ends of each edge obey its conservative lateral
    envelope. This does not model actuator delay or actual combined tire slip.
    """
    k = np.asarray(curvature, dtype=np.float64)
    ds = np.asarray(lengths, dtype=np.float64)
    if k.ndim != 1 or len(k) < 3 or ds.shape != k.shape:
        raise ValueError("Matching one-dimensional closed-track arrays with >=3 points required")
    if not np.isfinite(k).all() or not np.isfinite(ds).all() or np.any(ds <= 0.0):
        raise ValueError("Finite curvature and finite positive edge lengths required")
    if any(
        (
            not np.isfinite(v) or v <= 0.0
            for v in (speed_cap, lateral_limit, acceleration_limit, braking_limit)
        )
    ):
        raise ValueError("Finite positive speed/acceleration bounds required")
    k = np.abs(k)
    neighborhood = np.maximum.reduce([k, np.roll(k, 1), np.roll(k, -1)])
    v2_cap = np.minimum(speed_cap**2, lateral_limit / np.maximum(neighborhood, 1e-12))
    v2 = v2_cap.copy()
    n = len(k)
    for passes in range(1, n + 1):
        old = v2.copy()
        for i in range(n):
            j = (i + 1) % n
            v2[j] = min(v2[j], v2[i] + 2.0 * acceleration_limit * ds[i])
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            v2[i] = min(v2[i], v2[j] + 2.0 * braking_limit * ds[i])
        if np.max(old - v2) <= 1e-10:
            break
    else:
        raise RuntimeError("Periodic speed envelope did not converge")
    acceleration = (np.roll(v2, -1) - v2) / (2.0 * ds)
    edge_k = np.maximum(k, np.roll(k, -1))
    lateral = np.maximum(v2, np.roll(v2, -1)) * edge_k
    assert np.all(v2 <= v2_cap + 1e-09)
    assert np.all(acceleration <= acceleration_limit + 1e-08)
    assert np.all(acceleration >= -braking_limit - 1e-08)
    assert np.all(lateral <= lateral_limit + 1e-08)
    return SpeedEnvelope(np.sqrt(v2), acceleration, lateral, passes)
