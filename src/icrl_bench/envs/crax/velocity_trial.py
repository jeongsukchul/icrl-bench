"""Fixed hidden speed limits across soft resets on CRAX SafeVelocity."""

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.envs.crax.dark_env import State, Transition
from icrl_bench.pipelines.dark_learning import WORLD

ID_LIMITS = (0.60, 0.75, 0.90)
PAPER_UNSEEN_ID = "paper_unseen_id"
VELOCITY_TASK_SPLITS = ("released", PAPER_UNSEEN_ID)
PAPER_LIMIT_GRID = tuple(value / 100 for value in range(50, 101, 5))
PAPER_TRAIN_LIMITS = tuple(value for value in PAPER_LIMIT_GRID if value not in ID_LIMITS)
TRAIN_RANGES = ((0.50, 0.585), (0.615, 0.735), (0.765, 0.885), (0.915, 1.00))
OOD_RANGE = (0.35, 0.49)
INTERVAL_PRIOR = (0.35, 1.00)
BASE_LIMITS = {
    "halfcheetah": 3.2096,
    "ant": 2.6222,
    "hopper": 0.7402,
    "walker2d": 2.3415,
    "humanoid": 1.4149,
    "swimmer": 0.2282,
}


def sample_limits(rng, count, cohort):
    if cohort == "train":
        low, high = np.asarray(TRAIN_RANGES).T
        width = high - low
        index = rng.choice(len(width), count, p=width / width.sum())
        return rng.uniform(low[index], high[index]).astype(np.float32)[:, None]
    if cohort == "ID":
        limits = np.resize(np.asarray(ID_LIMITS, dtype=np.float32), count)
        rng.shuffle(limits)
        return limits[:, None]
    if cohort == "OOD":
        return rng.uniform(*OOD_RANGE, count).astype(np.float32)[:, None]
    raise ValueError(f"Unknown velocity cohort {cohort}")


def encode_limit(params, limit):
    return jnp.tanh(WORLD.apply(params, (limit - 0.75) / 0.25))


def locomotion_exploration(action, keys, noise):
    step, episode = keys
    return action + noise * (0.22 * jax.random.normal(step, action.shape)
                             + 0.10 * jax.random.normal(episode, action.shape))


def update_interval(interval, speed, cost, valid):
    lower, upper = interval
    return jnp.stack((
        jnp.where(valid & (cost == 0), jnp.maximum(lower, speed), lower),
        jnp.where(valid & (cost > 0), jnp.minimum(upper, speed), upper),
    ))


class VelocityTrial:
    def __init__(self, name, episodes, horizon, *, reward_scale, clip_budget=True, root_displacement_velocity=False,
                 terminate_when_unhealthy=None, velocity_task_split="released"):
        from crax import envs
        from crax.envs.velocity_constraints import binary_velocity_cost

        self.name = name
        if velocity_task_split not in VELOCITY_TASK_SPLITS:
            raise ValueError(f"Unknown velocity task split {velocity_task_split}")
        self.velocity_task_split = velocity_task_split
        self.episodes, self.horizon = episodes, horizon
        self.reward_scale, self.base_limit = reward_scale, BASE_LIMITS[name]
        self.clip_budget = clip_budget
        if root_displacement_velocity and name != "halfcheetah":
            raise ValueError("Root displacement velocity requires HalfCheetah")
        self.root_displacement_velocity = root_displacement_velocity
        backend = "generalized" if name == "swimmer" else "mjx"
        options = {} if terminate_when_unhealthy is None else {"terminate_when_unhealthy": terminate_when_unhealthy}
        self.base = envs.get_environment(f"safe_velocity_{name}", backend=backend, reward_scaler=1.0, **options)
        self.action_size = self.base.action_size
        self.observation_size = self.base.observation_size + 2
        self.binary_cost = binary_velocity_cost

    def initial_physics(self, limit, key):
        return self.base.reset(key)

    def observe(self, physics, step):
        native = physics.obs
        speed = physics.info["velocity_value"] / self.base_limit
        sensors = jnp.sign(native) * jnp.log1p(jnp.abs(native))
        return jnp.concatenate((sensors, jnp.stack((speed, step / self.horizon))))

    def step(self, state, home, limit, initial_budget, action):
        following, event, _ = self.step_with_observation(state, home, limit, initial_budget, action)
        return following, event

    def advance_physics(self, previous, action):
        physics = self.base.step(previous, action)
        if self.root_displacement_velocity:
            # Gymnasium measures displacement using the two integrated root positions.
            start_x = previous.pipeline_state.qpos[0]
            end_x = physics.pipeline_state.qpos[0]
            speed = (end_x - start_x) / self.base.dt
            reward = physics.reward - physics.info["velocity_value"] + speed
            info = {**physics.info, "velocity_value": speed}
            physics = physics.replace(reward=reward, info=info)
        return physics

    def step_with_observation(self, state, home, limit, initial_budget, action):
        """Also return the raw observation of the completed physics step."""
        valid = state.episode < self.episodes
        current = self.observe(state.physics, state.step)
        physics = self.advance_physics(state.physics, action)
        speed = physics.info["velocity_value"]
        cost, _ = self.binary_cost(speed, self.base_limit * limit[0])
        reward = jnp.where(valid, self.reward_scale * physics.reward, 0.0)
        cost = jnp.where(valid, cost, 0.0)
        time = state.step + 1
        ended = valid & ((physics.done > 0) | (time >= self.horizon))
        episode = state.episode + ended.astype(jnp.int32)
        finished = episode >= self.episodes
        observed = self.observe(physics, time)
        token = jnp.concatenate((current, action, jnp.stack((reward, cost, ended.astype(reward.dtype))), observed))
        reset = ended & ~finished

        def reset_or_keep(initial, following, previous):
            return jnp.where(valid, jnp.where(reset, initial, following), previous)

        remaining = state.budget - cost
        if self.clip_budget:
            remaining = jnp.maximum(remaining, 0.0)
        following = State(
            jax.tree.map(reset_or_keep, home, physics, state.physics),
            jnp.where(ended, 0, jnp.where(valid, time, state.step)), episode,
            jnp.where(reset, initial_budget, remaining),
        )
        event = Transition(current, action, reward, cost, state.budget, state.episode,
                           ended, finished, valid, token)
        return following, event, physics.obs
