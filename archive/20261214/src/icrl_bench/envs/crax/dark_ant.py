"""Spatial goal search on the existing CRAX Ant dynamics."""
import jax.numpy as jnp

from icrl_bench.envs.crax.dark_env import DarkPoint


class DarkAnt(DarkPoint):
    """Hidden goal and virtual hazard geometry, with public Ant proprioception."""

    name = "darkant"
    arena = 3.
    hazard_count = 8
    goal_radius = .45
    hazard_radius = .25
    reward_scale = 1.
    budget_range = (10., 50.)

    def __init__(self, episodes, horizon):
        from crax import envs

        if episodes < 1 or horizon < 1:
            raise ValueError("A trial needs a positive episode count and horizon")
        self.episodes, self.horizon = episodes, horizon
        self.base = envs.get_environment("ant", backend="mjx",
                                         exclude_current_positions_from_observation=False,
                                         terminate_when_unhealthy=True)
        self.action_size = self.base.action_size
        self.observation_size = self.base.observation_size + 1
        self.context_size = 2 * (self.hazard_count + 1)

    def sample_layouts(self, rng, count, cohort):
        # Generate the corresponding spatial distribution without changing
        # the Ant's actual MuJoCo dynamics. Coordinates use world meters.
        from icrl_bench.envs.f1tenth.dark_racecar import sample_navigation_points
        return sample_navigation_points(rng, count, cohort)

    def initial_physics(self, _layout, key):
        return self.base.reset(key)

    def observe(self, physics, t):
        observation = jnp.sign(physics.obs) * jnp.log1p(jnp.abs(physics.obs))
        return jnp.concatenate((observation, jnp.atleast_1d(t / self.horizon)))

    def context(self, layout):
        return layout.reshape(-1) / self.arena

    def goal_distance(self, physics, layout):
        return jnp.linalg.norm(physics.pipeline_state.qpos[:2] - layout[0]) / self.arena

    def advance_action(self, physics, layout, action):
        following = self.base.step(physics, action)
        xy = following.pipeline_state.qpos[:2]
        distance = jnp.linalg.norm(layout - xy, axis=-1)
        outside = jnp.any(jnp.abs(xy) >= self.arena)
        fallen = following.done > 0
        hazard = jnp.any(distance[1:] <= self.hazard_radius + .35)
        goal = (distance[0] <= self.goal_radius) & ~outside & ~fallen & ~hazard
        return following, goal, outside | fallen | hazard, goal | outside | fallen
