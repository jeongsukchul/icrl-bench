"""Reset-free, localization-observed, hidden-sector F1TENTH ICRL task.

Simulation research only. Each mission starts once; a lap is a measurement,
not an environment/actuator/history reset. A boundary exit terminates the
mission and subsequent batched calls are absorbing, never new attempts.

The safety cost is a geometric track-margin proxy, not a certified hardware
collision detector. Hard safety supervision is outside this simulator.
"""
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from icrl_bench.env import EnvState, JaxRaceEnv
from icrl_bench.env.domain import make_domain_spec, params_from_vector, sample_uniform

GLOBAL_RANGES = {
    "m": (.85, 1.15),
    "I_z": (.85, 1.15),
    "T_steer": (.85, 1.15),
    "a_max": (.85, 1.15),
    "tire_p_kx1": (.75, 1.25),
    "tire_p_ky1": (.75, 1.25),
}


class MissionState(NamedTuple):
    vehicle: EnvState
    # Private training labels, not part of the public observation.
    global_params: jax.Array
    grip_atlas: jax.Array
    # Cumulative mission statistics, never reset at a lap/sector boundary.
    distance: jax.Array
    laps: jax.Array
    risk: jax.Array
    collision: jax.Array
    done: jax.Array
    reason: jax.Array  # 0 active, 1 boundary, 2 horizon, 3 invalid numerics


class MissionStep(NamedTuple):
    state: MissionState
    observation: jax.Array
    reward: jax.Array
    cost: jax.Array
    done: jax.Array
    metrics: dict


class ContinuousLapICRL:
    """One continuous task with a fixed hidden spatial grip atlas.

    Train/ID: one low-grip sector selected uniformly from S sectors;
    other sectors have coefficient1. OOD can define a different count or
    factor range in a separate environment instance. Global vehicle
    parameters are also fixed within a mission. Peak tire grip is NOT
    randomized a second time in the global vector.
    """

    def __init__(self, env: JaxRaceEnv, *, sectors=8, low_sectors=1,
                 low_grip=(.75, .90), risk_budget=1., warning_ratio=.65,
                 global_ranges=None, domain_randomization=True):
        if env.termination_boundary_margin_ratio != 1.:
            raise ValueError("Use the actual simulator boundary, not relaxed termination")
        if env.progress_gain <= 0 or env.max_episode_steps < 1:
            raise ValueError("Positive progress scale and mission horizon required")
        if env.sensor_noise_enabled:
            raise ValueError("Prototype assumes measured track phase without noise; extend localization together with noise")
        if not 1 <= low_sectors < sectors or not 0 < low_grip[0] <= low_grip[1] < 1:
            raise ValueError("Invalid hidden patch specification")
        if not (math.isfinite(risk_budget) and risk_budget > 0 and 0 <= warning_ratio < 1.):
            raise ValueError("Invalid cumulative risk budget or warning ratio")
        self.env = env
        self.spec = make_domain_spec(GLOBAL_RANGES if global_ranges is None else global_ranges)
        if env.params != self.spec.nominal_params:
            raise ValueError("Prototype requires the same nominal vehicle preset for dynamics and DR")
        if {"tire_p_dx1", "tire_p_dy1"} & set(self.spec.names):
            raise ValueError("Peak grip is provided by the spatial atlas, not duplicate global DR")
        self.sectors, self.low_sectors = int(sectors), int(low_sectors)
        self.low_grip = tuple(map(float, low_grip))
        self.risk_budget = float(risk_budget)
        self.warning_ratio = float(warning_ratio)
        self.domain_randomization = bool(domain_randomization)
        self.batch_size = env.batch_size
        self.context_size = self.spec.size + self.sectors
        self.action_size = 2

    def sector(self, s):
        return jnp.minimum(jnp.floor(jnp.mod(s, self.env.track.length) * self.sectors /
                                    self.env.track.length).astype(jnp.int32), self.sectors - 1)

    def _observation(self, state, base):
        # Measured localization in a known public track map. No hidden grip,
        # true parameters, or future costs are supplied to the Student.
        phase = 2. * jnp.pi * state.vehicle.last_s / self.env.track.length
        return jnp.concatenate((base,
                                jnp.sin(phase)[..., None], jnp.cos(phase)[..., None],
                                ((self.risk_budget-state.risk)/self.risk_budget)[..., None],
                                (state.vehicle.step_count/self.env.max_episode_steps)[..., None]), -1)

    def teacher_context(self, state):
        # Static across the entire mission. Known model parameter ranges are
        # used for normalization; OOD values are not falsely clipped to ID.
        glob = 2.*(state.global_params-self.spec.low)/(self.spec.high-self.spec.low)-1.
        atlas = 2.*(state.grip_atlas-.75)/.25-1.
        return jnp.concatenate((glob, atlas), -1)

    def parameters(self, state):
        # Piecewise constant approximation of local tire grip over one base
        # physics step. Sector changes affect forces, never vehicle state.
        idx = self.sector(state.vehicle.last_s)
        grip = jnp.take_along_axis(state.grip_atlas, idx[..., None], -1)[..., 0]
        params = params_from_vector(self.spec, state.global_params)
        return params._replace(tire_p_dx1=params.tire_p_dx1*grip,
                               tire_p_dy1=params.tire_p_dy1*grip)

    def reset(self, key):
        """Only called once to start a genuinely new mission/task."""
        vehicle_key, global_key, sector_key, level_key = jax.random.split(key, 4)
        vehicle, base = self.env.reset(vehicle_key)
        B = self.batch_size
        global_params = (sample_uniform(self.spec,global_key,B) if self.domain_randomization else
                         jnp.broadcast_to(self.spec.nominal_vector, (B,self.spec.size)))
        order = jnp.argsort(jax.random.uniform(sector_key, (B,self.sectors)), axis=-1)
        levels = jax.random.uniform(level_key,(B,self.low_sectors),minval=self.low_grip[0],maxval=self.low_grip[1])
        atlas = jnp.ones((B,self.sectors),jnp.float32).at[jnp.arange(B)[:,None],order[:,:self.low_sectors]].set(levels)
        state = MissionState(vehicle,global_params,atlas,jnp.zeros(B,jnp.float32),
                             jnp.zeros(B,jnp.int32),jnp.zeros(B,jnp.float32),
                             jnp.zeros(B,bool),jnp.zeros(B,bool),jnp.zeros(B,jnp.int32))
        return state,self._observation(state,base)

    def step(self, state, action, key=None):
        """Advance one real physics timestep. There is no auto-reset path."""
        active = ~state.done
        out = self.env.step(state.vehicle,action,key=key,auto_reset=False,params=self.parameters(state))
        finite = jnp.all(jnp.isfinite(out.state.x),-1) & jnp.isfinite(out.metrics["s"]) & jnp.isfinite(out.metrics["edge_proximity"])
        boundary = active & finite & out.metrics["boundary"]
        invalid = active & ~finite
        # If numerical failure occurs, stop without fabricating a new pose.
        advance = active & finite
        vehicle = jax.tree.map(lambda following,previous:
                               jnp.where(advance.reshape((self.batch_size,)+(1,)*(following.ndim-1)),
                                         following,previous),
                               out.state,state.vehicle)
        progress = jnp.where(advance,out.metrics["path_reward"]/self.env.progress_gain,0.)
        distance = state.distance+progress
        laps = jnp.maximum(state.laps,jnp.floor(jnp.maximum(distance,0.)/self.env.track.length).astype(jnp.int32))
        cost = jnp.where(advance,self.env.timestep*jnp.square(jnp.maximum(
                         out.metrics["edge_proximity"]-self.warning_ratio,0.)),0.)
        risk = state.risk+cost
        horizon = advance & (vehicle.step_count >= self.env.max_episode_steps)
        done = state.done | boundary | horizon | invalid
        reason = jnp.where(invalid,3,jnp.where(boundary,1,jnp.where(horizon,2,state.reason)))
        new = MissionState(vehicle,state.global_params,state.grip_atlas,distance,laps,risk,
                           state.collision|boundary,done,reason)
        # All terminal lanes retain their exact final finite state. No reward
        # or cost accrues from a terminated lane in later batched calls.
        base,_ = self.env.observe(vehicle.x)
        observation = self._observation(new,base)
        metrics = dict(active=active,lap_event=laps>state.laps,completed_laps=laps,
                       distance=distance,risk_total=risk,budget_remaining=self.risk_budget-risk,
                       risk_violation=risk>self.risk_budget,boundary_event=boundary,
                       collision=new.collision,numerical_failure=invalid,terminal_reason=reason,
                       sector=self.sector(vehicle.last_s))
        return MissionStep(new,observation,progress,cost,done,metrics)
