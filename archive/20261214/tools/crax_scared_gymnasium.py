"""Native HalfCheetah physics and the released SCARED trial boundary contract."""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import sha
from icrl_bench.envs.crax.velocity_trial import BASE_LIMITS


class GymnasiumHalfCheetah:
    """Use the stock physics underneath SafetyHalfCheetahVelocity-v1."""

    base_limit = BASE_LIMITS["halfcheetah"]
    action_size = 6
    observation_size = 17
    reward_scale = 0.1
    backend = "mujoco_cpu"

    def __init__(self, episodes, horizon):
        import gymnasium
        import mujoco
        from gymnasium.envs.mujoco.half_cheetah_v4 import HalfCheetahEnv

        self.episodes, self.horizon = episodes, horizon
        # Construct the base environment directly to avoid Gymnasium's 1000-step TimeLimit.
        self.make_env = HalfCheetahEnv
        with HalfCheetahEnv() as prototype:
            self.home_pose = jnp.asarray(prototype.init_qpos)
            self.home_velocity = jnp.asarray(prototype.init_qvel)
        xml = Path(gymnasium.__file__).parent / "envs/mujoco/assets/half_cheetah.xml"
        self.versions = dict(gymnasium=gymnasium.__version__, mujoco=mujoco.__version__, xml_sha256=sha(xml))

    def initial_physics(self, seed):
        # Couple the poses across CRAX and native simulations using CRAX's reset draws.
        _, pose, velocity = jax.random.split(jax.random.fold_in(seed, 19), 3)
        qpos = self.home_pose + jax.random.uniform(pose, self.home_pose.shape, minval=-0.1, maxval=0.1)
        qvel = self.home_velocity + 0.1 * jax.random.normal(velocity, self.home_velocity.shape)
        return qpos, qvel


def make_native_collector(task, scale, *, sample=True, encoder="transformer"):
    decisions = task.episodes * task.horizon
    observation_end = 1 + task.observation_size
    feature_size = observation_end + 1 + task.action_size
    poses = jax.jit(jax.vmap(task.initial_physics))
    environments = {}

    @partial(jax.jit, donate_argnums=(4,))
    def act(weights, spectral, norm, features, cache, position, policy_key):
        latent, cache = net.cached_sequence(weights, spectral, norm, features, cache, position)
        distribution = net.actor_distribution(weights, "actor", latent, primary=True)
        following = (net.tanh_sample(distribution, jax.random.fold_in(policy_key, position))
                     if sample else jnp.tanh(distribution[0]))
        return following, cache

    def collect(weights, spectral, norm, layouts, budgets, seeds, policy_key):
        worlds = len(budgets)
        if worlds not in environments:
            environments[worlds] = [task.make_env() for _ in range(worlds)]
        envs = environments[worlds]
        qpos, qvel = jax.device_get(poses(seeds))
        limits = np.asarray(layouts[:, 0], dtype=np.float64) * task.base_limit
        remaining = budgets.copy()
        frames = np.zeros((worlds, decisions + 1, feature_size + 7), dtype=np.float32)
        frames[:, 0, 0] = budgets
        for i, env in enumerate(envs):
            env.reset(seed=0)
            env.set_state(qpos[i], qvel[i])
            frames[i, 0, 1:observation_end] = env._get_obs()

        cache = net.init_cache(worlds, decisions, encoder=encoder)
        for position in range(decisions):
            action, cache = act(weights, spectral, norm, frames[:, position, :feature_size],
                                cache, np.int32(position), policy_key)
            actions = np.asarray(action)
            episode = position // task.horizon
            ended = (position + 1) % task.horizon == 0
            terminal = position + 1 == decisions
            frame = frames[:, position + 1]
            for i, env in enumerate(envs):
                observation, reward, terminated, truncated, info = env.step(actions[i])
                if terminated or truncated:
                    raise RuntimeError("Unexpected native HalfCheetah outer termination")
                speed = info["x_velocity"]
                cost = float(speed > limits[i])
                if ended:
                    # The wrapper restores the pose and budget while returning the previous terminal observation.
                    env.set_state(qpos[i], qvel[i])
                    remaining[i] = budgets[i]
                else:
                    remaining[i] -= cost
                stored_reward = reward * task.reward_scale
                frame[i, 0] = remaining[i]
                frame[i, 1:observation_end] = observation
                frame[i, observation_end] = scale * stored_reward
                frame[i, observation_end + 1:feature_size] = actions[i]
                frame[i, feature_size:] = (stored_reward, cost, episode, ended, terminal, 1, speed / task.base_limit)
        return frames

    return collect
