"""JAX MPPI for a circular centerline and the repository's STD vehicle model."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.env.dynamics import rk4_step, speed_steering_angle_action, vehicle_dynamics_std
from icrl_bench.env.track import wrap_angle


@dataclass(frozen=True)
class Circle:
    center: tuple[float, float]
    radius: float
    half_width: float
    direction: int

    @classmethod
    def from_track(cls, track):
        xy = np.column_stack((track.xs, track.ys)).astype(np.float64)
        origin = xy.mean(axis=0)
        points = xy - origin
        system = np.column_stack((2.0 * points, np.ones(len(points))))
        offsets, _, rank, _ = np.linalg.lstsq(system, (points**2).sum(axis=1), rcond=None)
        center = origin + offsets[:2]
        radii = np.linalg.norm(xy - center, axis=1)
        radius = float(radii.mean())
        width = float(np.asarray(track.widths).min()) / 2.0
        if rank < 3 or width <= 0 or np.max(np.abs(radii - radius)) > min(0.03, 0.1 * width):
            raise ValueError("MPPI requires a circular centerline")
        angles = np.unwrap(np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0]))
        return cls(tuple(center.tolist()), radius, width, 1 if angles[-1] > angles[0] else -1)


class CircleMPPI:
    """The planner receives the measured state and one fixed nominal parameter set."""

    def __init__(self, circle, nominal, dt, hold_steps, *, target_speed, horizon, samples, temperature=0.8):
        if min(dt, temperature, hold_steps) <= 0 or horizon < 2 or samples < 2:
            raise ValueError("MPPI requires a positive step and temperature and at least two steps and samples")
        if not 0 < target_speed < nominal.v_max:
            raise ValueError("Target speed must be within forward vehicle speed limits")
        self.circle = circle
        self.nominal = nominal
        self.dt = dt
        self.hold_steps = hold_steps
        self.target_speed = target_speed
        self.horizon = horizon
        self.samples = samples
        self.temperature = temperature
        self.noise_scale = jnp.array([0.10, 0.06], dtype=jnp.float32)
        steering = circle.direction * np.arctan((nominal.lf + nominal.lr) / circle.radius) / nominal.s_max
        self.feedforward = jnp.array([steering, self.normalized_speed(target_speed)], dtype=jnp.float32)
        self.lower = jnp.array([-1.0, self.normalized_speed(0.0)], dtype=jnp.float32)
        self.upper = jnp.array(
            [1.0, self.normalized_speed(min(target_speed + 0.9, nominal.v_max))], dtype=jnp.float32
        )
        self.feedforward = jnp.clip(self.feedforward, self.lower, self.upper)

    def normalized_speed(self, speed):
        return 2 * (speed - self.nominal.v_min) / (self.nominal.v_max - self.nominal.v_min) - 1

    def initial_controls(self, worlds):
        return jnp.broadcast_to(self.feedforward, (self.horizon, worlds, 2))

    def _rollout(self, state, controls):
        def advance(x, action):
            def physics_step(_, current):
                use = speed_steering_angle_action(action, current, self.nominal, self.dt)
                return rk4_step(vehicle_dynamics_std, current, use, self.dt, self.nominal)

            after = jax.lax.fori_loop(0, self.hold_steps, physics_step, x)
            return after, after

        return jax.lax.scan(advance, state, controls)[1]

    def _state_cost(self, state):
        radial = state[..., :2] - jnp.asarray(self.circle.center, dtype=state.dtype)
        error = jnp.linalg.norm(radial, axis=-1) - self.circle.radius
        tangent = jnp.arctan2(radial[..., 1], radial[..., 0]) + self.circle.direction * (0.5 * jnp.pi)
        course_error = wrap_angle(state[..., 4] + state[..., 6] - tangent)
        speed_error = state[..., 3] - self.target_speed
        half_width = self.circle.half_width
        near_edge = jnp.maximum(jnp.abs(error) / half_width - 0.75, 0.0)
        return (
            (error / (0.5 * half_width)) ** 2
            + 0.5 * (course_error / 0.3) ** 2
            + (speed_error / 0.65) ** 2
            + 20.0 * near_edge**2
            + 0.06 * (state[..., 6] / 0.2) ** 2
        )

    def plan(self, state, controls, key):
        """Optimize a bounded plan and return its first command, shift, and predicted XY."""
        # Use common proposal noise for different plants so paired comparisons
        # differ only through their measured states after actuation.
        perturbation = self.noise_scale * jax.random.normal(key, (self.horizon, self.samples, 2))
        perturbation = perturbation.at[:, 0, :].set(0.0)
        candidates = jnp.clip(controls[:, :, None] + perturbation[:, None], self.lower, self.upper)
        start = jnp.broadcast_to(state[:, None], (len(state), self.samples, state.shape[-1]))
        predicted = self._rollout(start, candidates)
        stage = self._state_cost(predicted)
        increments = jnp.diff(candidates, axis=0)
        smoothness = 0.06 * jnp.square(increments / self.noise_scale).sum(axis=(0, -1))
        # Gaussian importance correction with a prior centered on feedforward.
        # The state costs use bounded actions and the correction uses the noise
        # of the proposals before clipping.
        shifted = (controls - self.feedforward) / self.noise_scale**2
        correction = self.temperature * jnp.einsum("tba,tka->bk", shifted, perturbation)
        cost = stage.sum(axis=0) + stage[-1] + smoothness + correction
        cost = jnp.where(jnp.isfinite(cost), cost, 1e8)
        weight = jax.nn.softmax(-cost / self.temperature, axis=-1)
        updated = jnp.einsum("bk,tbka->tba", weight, candidates)
        forecast = self._rollout(state, updated)[..., :2]
        warmed = jnp.concatenate((updated[1:], updated[-1:]), axis=0)
        return jnp.clip(updated[0], self.lower, self.upper), warmed, forecast
