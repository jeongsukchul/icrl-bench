"""CRAX environments and scenario distributions for the released SCARED protocol."""

import hashlib

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.envs.crax.dark_env import DarkPoint
from icrl_bench.envs.crax.velocity_trial import ID_LIMITS, OOD_RANGE, PAPER_TRAIN_LIMITS, PAPER_UNSEEN_ID
from icrl_bench.envs.scared import ScaredGoal, sample_goal_layouts

POINT_TRAIN_ALPHA = -0.3
POINT_OOD_ALPHA = 0.3
POINT_BUDGET = (10.0, 50.0)
POINT_EXAMPLE_BUDGET = (0.0, 10.0)
VELOCITY_LIMITS = (0.5, 2.0)
VELOCITY_BUDGET = (0.0, 5.0)
TRAIN_WORLDS = 20
UPDATES_PER_EPOCH = 1000


class ReleasedDarkPoint(DarkPoint):
    """Eight hazards and five cost checks per decision on the CRAX Point body."""

    observation_size = 23
    released_goal_observation = True
    hazard_count = 8
    goal_radius = 0.30
    hazard_radius = 0.20
    physics_frames = 10
    physics_timestep = 0.002
    action_repeats = 5

    def __init__(self, episodes, horizon, *, alpha=0.3):
        super().__init__(episodes, horizon)
        self.alpha = alpha

    def initial_physics(self, layout, key):
        yaw = jax.random.uniform(key, (), minval=-jnp.pi, maxval=jnp.pi)
        pose = self.base.sys.qpos0.at[2].set(yaw)
        home = self.base.pipeline_init(pose, jnp.zeros(self.base.sys.nv))
        return home.replace(mocap_pos=home.mocap_pos.at[self.objects, :2].set(layout))

    def observe(self, physics, _t):
        accel, velocity, gyro, magnetometer = physics.sensordata[:12].reshape(4, 3)
        rotation = physics.xmat[self.base.agent_body_index].reshape(-1)
        return jnp.concatenate((accel, rotation, physics.qpos[:2], gyro, magnetometer, velocity))

    def advance_action(self, physics, layout, action):
        def advance(_, carry):
            def step(values):
                current, _, cost = values
                following = self.base.pipeline_step(current, action)
                distances = jnp.sum(jnp.square(layout - following.qpos[:2]), axis=-1)
                goal = distances[0] <= self.goal_radius**2
                incurs_cost = jnp.any(distances[1:] < self.hazard_radius**2)
                return following, goal, cost + incurs_cost

            return jax.lax.cond(carry[1], lambda value: value, step, carry)

        physics, goal, cost = jax.lax.fori_loop(
            0, self.action_repeats, advance, (physics, jnp.bool_(False), jnp.float32(0.0))
        )
        return physics, goal, cost, goal


def point_layouts(rng, count, alpha):
    """Use the release's coordinate-wise exponential placement bias and keepouts."""
    return sample_goal_layouts(rng, count, alpha, include_vase=False)


def scenario_parameters(task, cohort):
    if isinstance(task, ReleasedDarkPoint):
        alpha = {
            "train": -task.alpha, "ID": -task.alpha, "OOD": task.alpha,
            "release_test": 0.0, "example_budget": 0.0,
        }[cohort]
        budget = POINT_EXAMPLE_BUDGET if cohort == "example_budget" else POINT_BUDGET
        return alpha, budget
    if hasattr(task, "sample_layouts"):
        return None, task.budget_range
    if getattr(task, "velocity_task_split", None) == PAPER_UNSEEN_ID:
        limits = {"train": PAPER_TRAIN_LIMITS, "ID": ID_LIMITS, "OOD": OOD_RANGE}[cohort]
    else:
        limits = {"train": VELOCITY_LIMITS, "ID": VELOCITY_LIMITS, "OOD": OOD_RANGE}[cohort]
    return limits, VELOCITY_BUDGET


def scenarios(task, rng, count, cohort, seed):
    if hasattr(task, "native_scenarios"):
        return task.native_scenarios(rng, count, cohort)
    setting, budget_range = scenario_parameters(task, cohort)
    if isinstance(task, ReleasedDarkPoint):
        tasks = point_layouts(rng, count, setting)
    elif hasattr(task, "sample_layouts"):
        tasks = task.sample_layouts(rng, count, cohort)
    elif getattr(task, "velocity_task_split", None) == PAPER_UNSEEN_ID and cohort in ("train", "ID"):
        tasks = rng.choice(np.asarray(setting, dtype=np.float32), size=(count, 1))
    else:
        tasks = rng.uniform(*setting, size=(count, 1)).astype(np.float32)
    budgets = rng.uniform(*budget_range, size=count).astype(np.float32)
    return tasks, budgets, jax.random.split(seed, count)


def scenario_fingerprint(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.asarray(array).tobytes())
    return digest.hexdigest()


def ant_root_height_fraction(task, root_height, valid):
    lower, upper = task.base._healthy_z_range
    healthy = (root_height >= lower) & (root_height <= upper)
    return float(np.count_nonzero(healthy & valid) / np.count_nonzero(valid))


def evaluation_cohorts(task):
    if isinstance(task, ScaredGoal):
        return "ID", "OOD", "release_test"
    return ("ID", "OOD", "release_test", "example_budget") if isinstance(task, ReleasedDarkPoint) else ("ID", "OOD")


def target_updates(active_steps, nominal_steps, updates_per_epoch):
    return active_steps * updates_per_epoch // nominal_steps
