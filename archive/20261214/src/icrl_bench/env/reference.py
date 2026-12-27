"""Map speed reference and observation features used by PPO and RMA."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from icrl_bench.env.env import JaxRaceEnv
from icrl_bench.env.speed_profile import closed_speed_envelope
from icrl_bench.env.track import project_to_centerline, sample_lookahead
from icrl_bench.env.wrappers import F1TenthAdvWrapper


@dataclass(frozen=True)
class MapSpeedReference:
    ss: object
    speed_squared: object
    length: float
    speed_cap: float
    preview_distance: float = 8.0

    def at(self, s):
        positions = jnp.concatenate([self.ss, jnp.asarray([self.length], dtype=self.ss.dtype)])
        values = jnp.concatenate([self.speed_squared, self.speed_squared[:1]])
        return jnp.sqrt(jnp.interp(jnp.mod(s, self.length), positions, values))

    @classmethod
    def from_env(
        cls,
        env,
        *,
        speed_cap=10.0,
        lateral_utilization=0.8,
        acceleration_limit=2.0,
        braking_limit=2.0,
        preview_distance=8.0,
    ):
        if not 0 < lateral_utilization <= 1 or not np.isfinite(preview_distance) or preview_distance <= 0:
            raise ValueError("Positive preview and lateral utilization in (0,1] required")
        if speed_cap > env.params.v_max:
            raise ValueError("Reference cannot exceed the unchanged vehicle speed limit")
        ss = np.asarray(env.track.ss, dtype=np.float64)
        ds = np.diff(np.append(ss, env.track.length))
        envelope = closed_speed_envelope(
            np.asarray(env.track.curvatures),
            ds,
            speed_cap=speed_cap,
            lateral_limit=lateral_utilization * float(env.params.tire_p_dy1) * 9.81,
            acceleration_limit=acceleration_limit,
            braking_limit=braking_limit,
        )
        return cls(
            jnp.asarray(ss, dtype=jnp.float32),
            jnp.asarray(envelope.speed**2, dtype=jnp.float32),
            float(env.track.length),
            float(speed_cap),
            float(preview_distance),
        )


_ENV_FIELDS = (
    "track",
    "params",
    "batch_size",
    "timestep",
    "max_episode_steps",
    "progress_gain",
    "out_of_bounds_penalty",
    "negative_vel_penalty",
    "lookahead_n_points",
    "lookahead_ds",
    "sparse_width_obs",
    "normalize_obs",
    "mask_track_obs",
    "steering_delay_steps",
    "slip_reward_enabled",
    "slip_reward_path_weight",
    "slip_reward_slip_weight",
    "slip_reward_target_deg",
    "slip_reward_width_deg",
    "slip_reward_shape",
    "edge_penalty_weight",
    "edge_penalty_start_ratio",
    "termination_boundary_margin_ratio",
    "sensor_noise_enabled",
    "sensor_noise_s_std",
    "sensor_noise_n_std",
    "sensor_noise_psi_std",
)


class ReferenceRaceEnv(JaxRaceEnv):
    def __init__(self, base_env, reference):
        super().__init__(**{name: getattr(base_env, name) for name in _ENV_FIELDS})
        if self.mask_track_obs:
            raise ValueError("This experiment requires unmasked map observations")
        self.speed_reference = reference

    def observe(self, x, key=None):
        s, ey, ephi, idx = project_to_centerline(self.track, x[..., 0], x[..., 1], x[..., 4])
        s_obs, ey_obs, ephi_obs = self._apply_sensor_noise(s, ey, ephi, key)
        curvatures, widths = sample_lookahead(
            self.track,
            s_obs,
            n_points=self.lookahead_n_points,
            ds=self.lookahead_ds,
            sparse_widths=self.sparse_width_obs,
        )
        obs = jnp.concatenate(
            [
                x[..., 3:4] * jnp.cos(x[..., 6:7]),
                x[..., 3:4] * jnp.sin(x[..., 6:7]),
                ephi_obs[..., None],
                ey_obs[..., None],
                x[..., 5:6],
                x[..., 6:7],
                0.5 * (x[..., 7:8] + x[..., 8:9]),
                curvatures,
                widths,
            ],
            axis=-1,
        )
        ref = jnp.stack(
            [
                self.speed_reference.at(s_obs),
                self.speed_reference.at(s_obs + self.speed_reference.preview_distance),
            ],
            axis=-1,
        )
        if self.normalize_obs:
            obs = self._normalize_obs(obs)
            ref = jnp.clip(2.0 * ref / self.params.v_max - 1.0, -1.0, 1.0)
        return (jnp.concatenate([obs, ref], axis=-1), (s, ey, ephi, idx))


class ReferenceObservationWrapper(F1TenthAdvWrapper):
    def __init__(self, base_wrapper, reference):
        env = ReferenceRaceEnv(base_wrapper.env, reference)
        super().__init__(
            env,
            base_wrapper.domain_spec,
            auto_reset=base_wrapper.auto_reset,
            obs_history_len=base_wrapper.obs_history_len,
            obs_delay_min_steps=base_wrapper.obs_delay_min_steps,
            obs_delay_max_steps=base_wrapper.obs_delay_max_steps,
            asymmetric_critic=base_wrapper.asymmetric_critic,
            critic_privileged_state=base_wrapper.critic_privileged_state,
            action_repeat_steps=base_wrapper.action_repeat_steps,
            constraint_cost_type=base_wrapper.constraint_cost_type,
        )
        self.base_observation_size += 2
        extra = 2 * self.obs_history_len
        self.actor_observation_size += extra
        self.value_observation_size += extra
        self.observation_size = self.actor_observation_size
