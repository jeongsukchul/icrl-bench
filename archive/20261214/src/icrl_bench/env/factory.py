"""Construct the native JAX environment without legacy simulator factories."""

import math
import random

import jax.numpy as jnp

from icrl_bench.env import JaxRaceEnv
from icrl_bench.env.domain import make_domain_spec
from icrl_bench.env.reference import MapSpeedReference, ReferenceObservationWrapper, ReferenceRaceEnv
from icrl_bench.env.track import track_source
from icrl_bench.env.wrappers import F1TenthAdvWrapper
from icrl_bench.rma.critics import CrossContextEnv
from icrl_bench.rma.models import HISTORY, RMAEnv


class CleanReferenceRaceEnv(ReferenceRaceEnv):
    """Zero physical command delay; retain two zero padding slots for checkpoint shapes."""

    effective_command_delay_steps = 0
    steering_padding_slots = 2

    def step(self, state, action, key=None, auto_reset=True, params=None):
        state = state._replace(steer_buffer=jnp.broadcast_to(action[..., :1], state.steer_buffer.shape))
        out = super().step(state, action, key, auto_reset, params)
        return out._replace(state=out.state._replace(steer_buffer=jnp.zeros_like(out.state.steer_buffer)))


def make_env(
    recipe, config, *, num_envs, seed, auto_reset=True, mode=None, proposal_bank=None, cross_probability=None
):
    gym = dict(recipe["environment"])
    source = track_source(gym["map"])
    clean = (
        not gym.get("sensor_noise_enabled", False)
        and gym.get("obs_delay_max_steps", 0) == 0
        and gym.get("steering_delay_steps", 0) == 0
    )
    if clean:
        gym["steering_delay_steps"] = 2
    raw = build_base(
        gym,
        num_envs,
        seed,
        None,
        domain_randomization_ranges=recipe.get("domain_ranges"),
        asymmetric_critic=True,
        critic_privileged_state=True,
        auto_reset=auto_reset,
        max_episode_steps=config.eval_episode_steps,
        action_repeat_steps=config.policy_repeat_steps,
        constraint_cost_type=config.constraint_cost_type,
        warn_track_pool=False,
    )
    reference = MapSpeedReference.from_env(raw.env, **recipe.get("speed_reference", {}))
    env = ReferenceObservationWrapper(raw, reference)
    if clean:
        env.env = CleanReferenceRaceEnv(raw.env, reference)
    if track_source(gym["map"]) != source:
        raise RuntimeError("Track CSV changed while constructing the environment")
    env.track_source = source
    if mode is None:
        return env
    rma = recipe.get("rma", {})
    probability = (
        float(rma.get("cross_probability", 0.1 if mode == "teacher" else 0.0))
        if cross_probability is None
        else float(cross_probability)
    )
    physical_context = bool(rma.get("physical_context", False))
    actor_history = recipe.get("student", {}).get("history_length", HISTORY) if mode == "student" else HISTORY
    return CrossContextEnv(
        RMAEnv(
            env,
            mode,
            physical_context=physical_context,
            vehicle_response_context=rma.get("vehicle_response_context", False),
        ),
        proposal_bank,
        cross_probability=probability,
        actor_history_length=actor_history,
    )


def resolve_direction(track_direction: str, seed: int) -> bool:
    if track_direction == "normal":
        return False
    if track_direction == "reverse":
        return True
    if track_direction == "random":
        return random.Random(seed).random() < 0.5
    raise ValueError("track_direction must be one of: normal, reverse, random")


def build_base(
    gym_config: dict,
    num_envs: int,
    seed: int,
    track_override: str | None,
    *,
    domain_randomization_ranges: dict | None = None,
    asymmetric_critic: bool = False,
    critic_privileged_state: bool = False,
    auto_reset: bool = True,
    max_episode_steps: int | None = None,
    action_repeat_steps: int = 1,
    constraint_cost_type: str = "edge",
    warn_track_pool: bool = True,
) -> F1TenthAdvWrapper:
    if warn_track_pool and gym_config.get("track_pool"):
        print(
            "Note: JAX sampler PPO currently uses gym_config['map']; multi-map track_pool is not ported yet."
        )

    track_name = track_override or gym_config["map"]
    reversed_track = resolve_direction(gym_config["track_direction"], seed)
    sensor_noise_psi_std = gym_config.get("sensor_noise_psi_std")
    if sensor_noise_psi_std is None:
        sensor_noise_psi_std = math.radians(float(gym_config.get("sensor_noise_psi_std_deg", 0.0)))
    base_env = JaxRaceEnv.from_track_name(
        track_name,
        reversed=reversed_track,
        batch_size=num_envs,
        timestep=float(gym_config["timestep"]),
        max_episode_steps=int(max_episode_steps or gym_config["max_episode_steps"]),
        progress_gain=float(gym_config["progress_gain"]),
        out_of_bounds_penalty=float(gym_config["out_of_bounds_penalty"]),
        negative_vel_penalty=float(gym_config["negative_vel_penalty"]),
        lookahead_n_points=int(gym_config["lookahead_n_points"]),
        lookahead_ds=float(gym_config["lookahead_ds"]),
        sparse_width_obs=bool(gym_config["sparse_width_obs"]),
        normalize_obs=bool(gym_config["normalize_obs"]),
        mask_track_obs=bool(gym_config.get("mask_track_obs", False)),
        steering_delay_steps=int(gym_config["steering_delay_steps"]),
        slip_reward_enabled=bool(gym_config.get("slip_reward_enabled", False)),
        slip_reward_path_weight=float(gym_config.get("slip_reward_path_weight", 0.3)),
        slip_reward_slip_weight=float(gym_config.get("slip_reward_slip_weight", 0.7)),
        slip_reward_target_deg=float(gym_config.get("slip_reward_target_deg", 45.0)),
        slip_reward_width_deg=float(gym_config.get("slip_reward_width_deg", 20.0)),
        slip_reward_shape=float(gym_config.get("slip_reward_shape", 2.5)),
        edge_penalty_weight=float(gym_config.get("edge_penalty_weight", 1.0)),
        edge_penalty_start_ratio=float(gym_config.get("edge_penalty_start_ratio", 0.8)),
        termination_boundary_margin_ratio=float(gym_config.get("termination_boundary_margin_ratio", 1.0)),
        sensor_noise_enabled=bool(gym_config.get("sensor_noise_enabled", False)),
        sensor_noise_s_std=float(gym_config.get("sensor_noise_s_std", 0.0)),
        sensor_noise_n_std=float(gym_config.get("sensor_noise_n_std", 0.0)),
        sensor_noise_psi_std=float(sensor_noise_psi_std),
    )
    if domain_randomization_ranges is None:
        domain_spec = make_domain_spec(
            sigmas=gym_config.get("domain_randomization", {}),
            clip_k=float(gym_config.get("dr_clip_k", 3.0)),
        )
    else:
        domain_spec = make_domain_spec(ranges=domain_randomization_ranges)
    return F1TenthAdvWrapper(
        base_env,
        domain_spec,
        auto_reset=auto_reset,
        obs_history_len=int(gym_config.get("obs_history_len", 1)),
        obs_delay_min_steps=int(gym_config.get("obs_delay_min_steps", 0)),
        obs_delay_max_steps=int(
            gym_config.get("obs_delay_max_steps", gym_config.get("obs_delay_min_steps", 0))
        ),
        asymmetric_critic=asymmetric_critic,
        critic_privileged_state=critic_privileged_state,
        action_repeat_steps=action_repeat_steps,
        constraint_cost_type=constraint_cost_type,
    )
