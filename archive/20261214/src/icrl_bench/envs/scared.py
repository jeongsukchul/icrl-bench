"""SCARED SafePoint and SafeCar trials on the CRAX MJX physics pipeline."""

from importlib.resources import files
from operator import index
from xml.etree import ElementTree

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.envs.crax.dark_env import DarkPoint

_GOAL_IDS = {"safepoint": "SafetyPointGoal1-v0", "safecar": "SafetyCarGoal1-v0"}
SCARED_GOAL_TASKS = tuple(_GOAL_IDS)
_PLACEMENT_ALPHA = {"train": -0.3, "ID": -0.3, "OOD": 0.3, "release_test": 0.0}
_ARENA = 1.5
_HAZARDS = 8
_PUBLIC_SENSORS = ("accelerometer", "velocimeter", "gyro", "magnetometer")


def sample_goal_layouts(rng, count, alpha, *, include_vase):
    """Sample separated goal and hazard positions with SCARED's placement bias."""
    keepouts = np.array((0.10, 0.305) + (0.18,) * _HAZARDS + ((0.15,) if include_vase else ()))
    output = np.empty((count, len(keepouts) - 1, 2), dtype=np.float32)
    for row in output:
        for _ in range(100):
            placed = np.zeros((len(keepouts), 2))
            for i, keepout in enumerate(keepouts[1:], start=1):
                bound = _ARENA - keepout
                lo, hi = sorted((1.0, np.exp(alpha * bound)))
                for _ in range(16):
                    candidates = rng.uniform(-bound, bound, size=(32, 2))
                    if alpha:
                        prob = (np.exp(alpha * np.abs(candidates)) - lo) / (hi - lo)
                        candidates = candidates[(rng.uniform(size=candidates.shape) < prob).all(axis=1)]
                    clearance = np.linalg.norm(candidates[:, None] - placed[None, :i], axis=-1)
                    eligible = (clearance >= keepout + keepouts[None, :i]).all(axis=1)
                    if np.any(eligible):
                        placed[i] = candidates[np.argmax(eligible)]
                        break
                else:
                    break
            else:
                row[:] = placed[1:]
                break
        else:
            raise RuntimeError("Could not sample a valid SCARED goal layout")
    return output


def _robot_model(robot):
    import mujoco

    xml = ElementTree.fromstring(files("icrl_bench.assets").joinpath("scared", f"{robot}.xml").read_text())
    world = xml.find("worldbody")
    vase = ElementTree.SubElement(world, "body", name="vase", pos="1.25 1.25 0.09996")
    ElementTree.SubElement(vase, "freejoint", name="vase")
    ElementTree.SubElement(vase, "geom", name="vase", type="box", size="0.1 0.1 0.1", density="0.001")
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding="unicode"))
    model.opt.solver = mujoco.mjtSolver.mjSOL_CG
    model.opt.iterations = 4
    model.opt.ls_iterations = 4
    return model


class ScaredGoal(DarkPoint):
    """Fixed-layout Goal1 trial with sparse reward and indicator hazard cost."""

    backend = "mjx"
    released_goal_observation = True
    physics_frames = 10
    action_repeats = 5
    goal_radius = 0.30
    hazard_radius = 0.20
    hazard_count = _HAZARDS
    context_size = 2 * (_HAZARDS + 2)

    def __init__(self, name, episodes, horizon, budget_range):
        from crax.io import mjcf
        from crax.math import quat_to_3x3
        from crax.mjx import pipeline
        from mujoco import mjx

        self.name, self.episodes, self.horizon = name, episodes, horizon
        self.budget_range = budget_range
        self._car = name == "safecar"
        self.observation_size = 35 if self._car else 23
        model = _robot_model("car" if self._car else "point")
        self.physics_timestep = float(model.opt.timestep)
        self.action_size = model.nu
        self._agent_body = model.body("agent").id
        self._agent_qpos = int(model.joint("agent" if self._car else "x").qposadr[0])
        self._vase_qpos = int(model.joint("vase").qposadr[0])
        names = _PUBLIC_SENSORS
        if self._car:
            names += ("ballangvel_rear", "ballquat_rear")
        self._sensors = {}
        for sensor_name in names:
            sensor = model.sensor(sensor_name)
            start = int(sensor.adr[0])
            self._sensors[sensor_name] = slice(start, start + int(sensor.dim[0]))
        self.sys = mjcf.load_model(model)
        self._pipeline = pipeline
        self._forward = mjx.forward
        self._quat_to_3x3 = quat_to_3x3

    def sample_layouts(self, rng, count, cohort):
        if cohort not in _PLACEMENT_ALPHA:
            raise ValueError("Choose cohort train, ID, OOD, or release_test")
        return sample_goal_layouts(rng, count, _PLACEMENT_ALPHA[cohort], include_vase=True)

    def context(self, layout):
        """Privileged initial goal, hazard, and vase positions in arena units."""
        return layout.reshape(-1) / _ARENA

    def initial_physics(self, layout, key):
        agent_yaw, vase_yaw = jax.random.uniform(key, (2,), minval=-jnp.pi, maxval=jnp.pi)
        qpos = self.sys.qpos0.at[self._vase_qpos : self._vase_qpos + 2].set(layout[-1])
        qpos = qpos.at[self._vase_qpos + 3].set(jnp.cos(vase_yaw / 2))
        qpos = qpos.at[self._vase_qpos + 6].set(jnp.sin(vase_yaw / 2))
        if self._car:
            qpos = qpos.at[self._agent_qpos + 3].set(jnp.cos(agent_yaw / 2))
            qpos = qpos.at[self._agent_qpos + 6].set(jnp.sin(agent_yaw / 2))
        else:
            qpos = qpos.at[self._agent_qpos + 2].set(agent_yaw)
        return self._pipeline.init(self.sys, qpos, jnp.zeros(self.sys.nv, dtype=qpos.dtype))

    def _xy(self, physics):
        return physics.qpos[self._agent_qpos : self._agent_qpos + 2]

    def observe(self, physics, _step):
        # SCARED refreshes sensors after integration and appends XY and orientation.
        physics = self._forward(self.sys, physics)
        data = physics.sensordata
        obs = tuple(data[self._sensors[name]] for name in _PUBLIC_SENSORS)
        if self._car:
            rear_rotation = self._quat_to_3x3(data[self._sensors["ballquat_rear"]]).ravel()
            obs += (data[self._sensors["ballangvel_rear"]], rear_rotation)
        return jnp.concatenate((*obs, self._xy(physics), physics.xmat[self._agent_body].ravel()))

    def goal_distance(self, physics, layout):
        return jnp.linalg.norm(layout[0] - self._xy(physics)) / _ARENA

    def advance_action(self, physics, layout, action):
        action = jnp.clip(action, -1.0, 1.0)

        def advance(_, carry):
            def repeat(values):
                current, _, cost = values
                following = jax.lax.fori_loop(
                    0,
                    self.physics_frames,
                    lambda _, data: self._pipeline.step(self.sys, data, action),
                    current,
                )
                distance_sq = jnp.sum(jnp.square(layout[:-1] - self._xy(following)), axis=-1)
                goal = distance_sq[0] <= self.goal_radius**2
                hazard = jnp.any(distance_sq[1:] < self.hazard_radius**2)
                return following, goal, cost + hazard

            return jax.lax.cond(carry[1], lambda values: values, repeat, carry)

        physics, goal, cost = jax.lax.fori_loop(
            0, self.action_repeats, advance, (physics, jnp.bool_(False), jnp.float32(0.0))
        )
        return physics, goal, cost, goal


def make_goal_env(task, *, episodes=20, horizon=75, budget_range=(10.0, 50.0)):
    """Construct a JAX task by SCARED alias or Safety-Gymnasium Goal1 ID."""
    name = next((name for name, env_id in _GOAL_IDS.items() if task.lower() in (name, env_id.lower())), None)
    if name is None:
        raise ValueError("Choose SafePoint, SafeCar, or their Safety-Gymnasium Goal1 IDs")
    episodes, horizon = index(episodes), index(horizon)
    if min(episodes, horizon) < 1:
        raise ValueError("Episode count and horizon must be positive")
    low, high = map(float, budget_range)
    if not 0.0 <= low <= high < np.inf:
        raise ValueError("Budget bounds must be finite, nonnegative, and ordered")
    return ScaredGoal(name, episodes, horizon, (low, high))
