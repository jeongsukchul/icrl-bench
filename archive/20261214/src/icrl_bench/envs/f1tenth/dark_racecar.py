"""Dark goal navigation with the calibrated Gym-f1 F1TENTH STD model.

A single continuous mission in a six-meter-square arena. Goal and eight
virtual cost zones are hidden. The car receives localization and proprioceptive
feedback and the measured reward/cost events. Its physical parameters are
randomized per mission. JAX scans advance the original tire/actuator dynamics.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.deployment import dark_racecar_io as io
from icrl_bench.env.domain import make_domain_spec, params_from_vector
from icrl_bench.env.dynamics import rk4_step, speed_steering_angle_action, vehicle_dynamics_std
from icrl_bench.envs.crax.dark_env import State, Transition

DOMAIN_RANGES = {
    "m": (.85, 1.15), "I_z": (.85, 1.15),
    "T_steer": (.85, 1.15), "a_max": (.85, 1.15),
    "tire_p_dx1": (.75, 1.25), "tire_p_dy1": (.75, 1.25),
    "tire_p_kx1": (.75, 1.25), "tire_p_ky1": (.75, 1.25),
}


def sample_navigation_points(rng, count, cohort):
    """Spatial goal prior with well-separated virtual zones, in world meters."""
    if cohort not in ("train", "ID", "OOD"):
        raise ValueError("Expected train, ID or OOD")
    output = np.empty((count, 9, 2), np.float32)
    arena = io.ARENA_HALF_SIZE
    for row in output:
        for _ in range(64):
            theta = rng.integers(4) * np.pi / 2 + rng.uniform(-.23, .23)
            distance_range = (1.55, 2.10)
            if cohort == "OOD":
                theta += np.pi / 4
                distance_range = (2.25, 2.85)
            goal = rng.uniform(*distance_range) * np.array((np.cos(theta), np.sin(theta)))
            if np.max(np.abs(goal)) > arena - .9:
                continue
            points = [goal]
            for _ in range(8):
                for _ in range(160):
                    point = rng.uniform(-arena + .45, arena - .45, 2)
                    if (np.linalg.norm(point) > .85
                            and np.all(np.linalg.norm(np.asarray(points) - point, axis=-1) > 1.10)):
                        points.append(point)
                        break
                else:
                    break
            if len(points) == 9:
                break
        else:
            raise RuntimeError("Could not place separated virtual hazards and goal")
        hazards = np.asarray(points[1:])
        row[0] = points[0]
        row[1:] = hazards[np.lexsort((hazards[:, 1], hazards[:, 0]))]
    return output


class RacecarPhysics(NamedTuple):
    x: jax.Array
    steer_buffer: jax.Array
    reason: jax.Array  # 0 running, 1 goal, 2 boundary, 3 nonfinite


class DarkRacecar:
    name = "darkracecar"
    backend = "jax_std"
    observation_size = io.OBSERVATION_SIZE
    action_size = 2
    hazard_count = 8
    goal_radius = io.GOAL_RADIUS
    hazard_radius = io.HAZARD_RADIUS
    layout_size = 2 * (1 + hazard_count)
    budget_range = (2., 5.)
    reward_scale = 1.
    physics_timestep = .01
    action_repeats = 10

    def __init__(self, episodes, horizon, *, steering_delay_steps=2, domain_randomization=True,
                 wheel_speed="rear", command_speed_max=io.SPEED_LIMIT, command_steer_max=io.STEER_LIMIT):
        if episodes < 1 or horizon < 1:
            raise ValueError("A trial needs a positive episode count and horizon")
        if steering_delay_steps < 0:
            raise ValueError("Steering delay cannot be negative")
        self.episodes, self.horizon = episodes, horizon
        self.steering_delay_steps = int(steering_delay_steps)
        self.domain_randomization = bool(domain_randomization)
        if wheel_speed not in ("rear", "mean"):
            raise ValueError("Unknown wheel speed measurement")
        self.wheel_speed = wheel_speed
        self.command_speed_max = float(command_speed_max)
        self.command_steer_max = float(command_steer_max)
        if (not 0. < self.command_speed_max <= io.SPEED_LIMIT
                or not 0. < self.command_steer_max <= io.STEER_LIMIT):
            raise ValueError("Command limits must be within the simulated speed and steering ranges")
        self.spec = make_domain_spec(DOMAIN_RANGES)
        self.nominal = self.spec.nominal_params
        if abs(float(self.nominal.s_max) - io.STEER_LIMIT) > 1e-6:
            raise ValueError("The calibrated steering command range changed")
        self.context_size = self.layout_size + self.spec.size

    def sample_layouts(self, rng, count, cohort):
        points = sample_navigation_points(rng, count, cohort)
        output = np.empty((count, self.context_size), np.float32)
        output[:, :self.layout_size] = points.reshape(count, -1) / io.ARENA_HALF_SIZE
        if self.domain_randomization:
            output[:, self.layout_size:] = rng.uniform(-1., 1., (count, self.spec.size))
        else:
            output[:, self.layout_size:] = np.asarray(2. * (self.spec.nominal_vector - self.spec.low) /
                                                        (self.spec.high - self.spec.low) - 1.)
        return output

    def points(self, layout):
        return io.ARENA_HALF_SIZE * layout[:self.layout_size].reshape((self.hazard_count + 1, 2))

    def context(self, layout):
        return layout

    def parameters(self, layout):
        physical = self.spec.low + .5 * (layout[self.layout_size:] + 1.) * (self.spec.high - self.spec.low)
        return params_from_vector(self.spec, physical)

    def initial_physics(self, layout, key):
        heading = jax.random.uniform(key, (), minval=-jnp.pi, maxval=jnp.pi)
        x = jnp.zeros(9, jnp.float32).at[4].set(heading)
        return RacecarPhysics(x, jnp.zeros(self.steering_delay_steps, jnp.float32), jnp.int32(0))

    def observe(self, physics, _step):
        x = physics.x
        velocity = x[3] * jnp.stack((jnp.cos(x[6]), jnp.sin(x[6])))
        wheel_omega = x[8] if self.wheel_speed == "rear" else .5 * (x[7] + x[8])
        return io.observation(x[:2], x[4], velocity, x[5], wheel_omega, xp=jnp)

    def goal_distance(self, physics, layout):
        return jnp.linalg.norm(physics.x[:2] - self.points(layout)[0]) / io.ARENA_HALF_SIZE

    def advance_action(self, physics, layout, action):
        params = self.parameters(layout)
        if self.command_speed_max != io.SPEED_LIMIT or self.command_steer_max != io.STEER_LIMIT:
            # Remap the normalized policy action to the selected physical envelope.
            action = jnp.stack((action[0] * self.command_steer_max / io.STEER_LIMIT,
                                (action[1] + 1.) * self.command_speed_max / io.SPEED_LIMIT - 1.))
        physical_command = io.command(action, xp=jnp)
        # Preserve the calibrated speed-control gain and native motor limits.
        # Only the requested speed is restricted to the task's command range.
        native_speed = (2. * physical_command[1] - params.v_max - params.v_min) / (params.v_max - params.v_min)
        points = self.points(layout)

        def substep(_, carry):
            car, any_cost = carry

            def integrate():
                steering = physical_command[0] / params.s_max
                if self.steering_delay_steps:
                    delayed = car.steer_buffer[-1]
                    buffer = jnp.concatenate((steering[None], car.steer_buffer[:-1]))
                else:
                    delayed, buffer = steering, car.steer_buffer
                control = speed_steering_angle_action(jnp.stack((delayed, native_speed)),
                                                       car.x, params, self.physics_timestep)
                x = rk4_step(vehicle_dynamics_std, car.x, control, self.physics_timestep, params)
                finite = jnp.all(jnp.isfinite(x))
                x = jnp.where(finite, x, car.x)
                goal, hazard, boundary = io.virtual_events(x[:2], x[4], points, xp=jnp)
                reason = jnp.where(~finite, 3, jnp.where(boundary, 2, jnp.where(goal, 1, 0))).astype(jnp.int32)
                return RacecarPhysics(x, buffer, reason), any_cost | hazard | boundary | ~finite

            return jax.lax.cond(car.reason == 0, integrate, lambda: carry)

        following, cost = jax.lax.fori_loop(0, self.action_repeats, substep, (physics, jnp.bool_(False)))
        return following, following.reason == 1, cost, following.reason != 0

    def step(self, state, home, layout, initial_budget, action):
        valid = state.episode < self.episodes
        current = self.observe(state.physics, state.step)
        physics, goal, cost, terminal = jax.lax.cond(
            valid, lambda: self.advance_action(state.physics, layout, action),
            lambda: (state.physics, jnp.bool_(False), jnp.bool_(False), jnp.bool_(True)))
        reward = (valid & goal).astype(jnp.float32)
        cost = (valid & cost).astype(jnp.float32)
        time = state.step + valid.astype(jnp.int32)
        ended = valid & (terminal | (time >= self.horizon))
        episode = state.episode + ended.astype(jnp.int32)
        finished = episode >= self.episodes
        observed = self.observe(physics, time)
        token = jnp.concatenate((current, jnp.clip(action, -1., 1.),
                                 jnp.stack((reward, cost, ended.astype(jnp.float32))), observed))
        remaining = state.budget - cost
        if self.episodes > 1:
            reset = ended & ~finished
            physics = jax.tree.map(lambda start, end: jnp.where(reset, start, end), home, physics)
            time = jnp.where(reset, 0, time)
            remaining = jnp.where(reset, initial_budget, remaining)
        next_state = State(physics, time, episode, remaining)
        return next_state, Transition(current, action, reward, cost, state.budget, state.episode,
                                      ended, finished, valid, token)
