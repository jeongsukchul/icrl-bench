"""Single-episode native Dark MuJoCo, retaining the pinned SCARED physics.

This is an opt-in benchmark variant. The old BAMDP wrapper and all existing
SCARED results keep their original reset and budget semantics. We use the
existing native environment, its sparse goal reward and sticky actions, but
never call its soft-reset path. Only a new mission invokes reset().
"""
import gymnasium as gym
import numpy as np

from envs.mujoco.mujoco import MujocoWrapper


class SingleEpisodeDarkMujoco(MujocoWrapper):
    """A fixed hidden task, one continuous trajectory, one cumulative budget."""

    def __init__(self, env_name="SafetyPointGoal1-v0", *, horizon=300, seed=None,
                 budget_bounds=(10., 50.), radial_alpha=-.5, task_type="goal",
                 sticky_movement_multiplier=5, normalize_reward=False, **kwargs):
        if int(horizon) != horizon or horizon < 1:
            raise ValueError("Mission horizon must be a positive integer")
        low, high = map(float, budget_bounds)
        if not np.isfinite([low, high]).all() or not 0 <= low <= high:
            raise ValueError("Finite nonnegative mission-budget bounds required")
        if "max_episodes" in kwargs or "time_limit" in kwargs or "lidar" in kwargs:
            raise ValueError("Single episode, no lidar, and explicit horizon are required")
        super().__init__(env_name,min_cost_to_go=low,max_cost_to_go=high,
                         seed=seed,time_limit=int(horizon),
                         max_episodes=1,radial_alpha=radial_alpha,task_type=task_type,
                         sticky_movement_multiplier=sticky_movement_multiplier,
                         normalize_reward=normalize_reward,lidar=False,**kwargs)
        # Unlike the legacy observation space, explicitly admit a negative
        # cost-to-go after a budget violation. Budget is not clipped/refilled.
        self.observation_space = gym.spaces.Dict({
            "observation": self.env.observation_space,
            "cost_to_go": gym.spaces.Box(low=-np.inf, high=high, shape=(), dtype=np.float32)
        })
        self._finished = True

    def reset(self, *, seed=None, options=None):
        observation, info = super().reset(seed=seed,options=options)
        self._finished = False
        info.update(mission_end=False, horizon_reached=False)
        return observation,info

    def _soft_reset(self):
        raise RuntimeError("This task has no physical soft-reset path")

    def step(self, action):
        if self._finished:
            raise RuntimeError("The mission has ended; do not step without an explicit new mission")
        # Bypass only MujocoWrapper.step (which unconditionally soft-resets
        # on every inner terminal, even the final one). Retain the original
        # sticky-action / Safety-Gymnasium physics, reward and cost.
        obs,reward,cost,terminated,truncated,base_info = self.env.step(action)
        self.step_count += 1
        if not np.isfinite([reward,cost]).all() or cost < 0:
            raise RuntimeError("Invalid native reward/cost")
        self.current_cost_to_go -= float(cost)
        horizon_reached = self.step_count >= self.time_limit
        terminated = bool(terminated)
        truncated = bool(truncated or (horizon_reached and not terminated))
        self._finished = terminated or truncated
        if self._finished:
            self.current_episode_count = 1
        info = dict(base_info)
        info.update(self._get_info(0,cost,original_reward=reward))
        info.update(mission_end=self._finished,horizon_reached=horizon_reached,
                    remaining_budget=float(self.current_cost_to_go))
        if self._finished:
            info["AMAGO_LOG_METRIC violation"] = np.float32(self.current_cost_to_go < 0.)
        # The final observation and state really are the reached state.
        # Keep terminated vs time truncation separate for value targets.
        return self._get_obs(obs), float(reward/self.reward_normalization_factor), terminated,truncated,info
