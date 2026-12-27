"""RMA teacher motor/encoder, causal history and student observation contracts."""

import math
import operator
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax import linen as nn

from icrl_bench.rl.networks import GaussianPolicy
from icrl_bench.rma.context import (
    PHYSICAL_CONTEXT_DIMENSIONS,
    VEHICLE_RESPONSE_FIELDS,
    VehicleContextNormalization,
    simnorm,
    standardize_vehicle_context,
    vehicle_context,
    vehicle_response,
)

HISTORY, FRAME, PAIR, LATENT, BASE, CURRENT = 50, 16, 18, 8, 96, 98
TEACHER_OBS, STUDENT_OBS = 106, 998


def validate_history_length(value):
    try:
        steps = operator.index(value)
    except TypeError as exc:
        raise ValueError("Student history_length must be an integer") from exc
    if isinstance(value, bool) or not 1 <= steps <= HISTORY:
        raise ValueError(f"Student history_length must be in [1, {HISTORY}]")
    return steps


class EnvironmentEncoder(nn.Module):
    bounded: bool = True
    simnorm_dim: int | None = None

    @nn.compact
    def __call__(self, e, *, posterior=False):
        x = nn.elu(nn.Dense(256)(e))
        x = nn.elu(nn.Dense(128)(x))
        mean = nn.Dense(LATENT)(x)
        if posterior:
            log_variance = nn.Dense(
                LATENT,
                kernel_init=nn.initializers.zeros_init(),
                bias_init=nn.initializers.constant(-4.0),
                name="LogVariance",
            )(x)
            return mean, jnp.clip(log_variance, -8.0, 4.0)
        return self.control_context(mean)

    def control_context(self, x):
        if self.simnorm_dim is not None:
            return simnorm(x, self.simnorm_dim)
        return jnp.tanh(x) if self.bounded else x


class ContextDecoder(nn.Module):
    factor_dimension: int

    @nn.compact
    def __call__(self, latent):
        x = nn.elu(nn.Dense(128)(latent))
        x = nn.elu(nn.Dense(128)(x))
        return nn.Dense(self.factor_dimension, kernel_init=nn.initializers.zeros_init())(x)


class TeacherPolicy(nn.Module):
    hidden: tuple = (256, 256, 256)
    log_std: float = -2.0
    layer_norm: bool = False
    output_scale: float = 1.0

    noise_scale: float = 1.0
    freeze_log_std: bool = False
    bounded_context: bool = True
    factor_dimension: int = 8
    context_response: bool = False
    vehicle_context_normalization: VehicleContextNormalization | None = None
    simnorm_dim: int | None = None
    context_vae: bool = False

    @property
    def context_dimension(self):
        return LATENT

    def setup(self):
        if self.factor_dimension not in PHYSICAL_CONTEXT_DIMENSIONS:
            raise ValueError("Physical context must have 8, 16 or 20 fields")
        self.encoder = EnvironmentEncoder(self.bounded_context, self.simnorm_dim)
        if self.context_response:
            from icrl_bench.rma.response import ContextResponse

            self.response_head = ContextResponse()
        if self.context_vae:
            self.context_decoder = ContextDecoder(self.factor_dimension)
        self.motor = GaussianPolicy(
            2,
            hidden_layer_sizes=self.hidden,
            init_log_std=self.log_std,
            use_layer_norm=self.layer_norm,
            output_init_scale=self.output_scale,
        )

    def normalized_context(self, e):
        if e.shape[-1] != self.factor_dimension:
            raise ValueError("Encoder input must match the configured physical context c")
        if self.vehicle_context_normalization is not None:
            e = standardize_vehicle_context(e, *self.vehicle_context_normalization)
        return e

    def encode(self, e):
        return self.encoder(self.normalized_context(e))

    def reconstruct_context(self, factors, key=None):
        """Decode a Gaussian draw through the motor's context transform."""
        if not self.context_vae:
            raise ValueError("Context reconstruction requires a variational encoder")
        normalized = self.normalized_context(factors)
        mean, log_variance = self.encoder(normalized, posterior=True)
        latent = mean
        if key is not None:
            noise = jax.random.normal(key, mean.shape, dtype=mean.dtype)
            latent = mean + jnp.exp(0.5 * log_variance) * noise
        return self.context_decoder(self.encoder.control_context(latent)), normalized, mean, log_variance

    def act_with_latent(self, current, latent):
        mean, log_std = self.motor(jnp.concatenate([current, latent], axis=-1))
        if self.freeze_log_std:
            log_std = jax.lax.stop_gradient(log_std)
        if self.noise_scale != 1.0:
            log_std = log_std + math.log(self.noise_scale)
        return mean, log_std

    def predict_context_response(self, factors, frame, action):
        return self.response_head(self.encode(factors), frame, action)

    def __call__(self, obs):
        if obs.shape[-1] != CURRENT + self.factor_dimension:
            raise ValueError("Teacher receives current observations followed by physical context")
        factors = obs[..., CURRENT:]
        latent = self.encode(factors)
        if self.is_initializing():
            if self.context_response:
                self.response_head(latent, obs[..., :FRAME], jnp.zeros(obs.shape[:-1] + (2,), obs.dtype))
            if self.context_vae:
                self.reconstruct_context(factors)
        return self.act_with_latent(obs[..., :CURRENT], latent)


class StudentPolicy:
    """A deployment policy with no encoder call or dynamics-factor input."""

    def __init__(self, teacher, adapter, *, history_length=HISTORY):
        self.teacher, self.adapter = teacher, adapter
        self.history_length = validate_history_length(history_length)

    def critic_context(self, params, factors):
        return self.teacher.apply(params["teacher"], factors, method=self.teacher.encode)

    def apply(self, params, obs):
        if obs.shape[-1] != CURRENT + self.history_length * PAIR:
            raise ValueError("Student actor expects current observations plus its causal history")
        history = obs[..., CURRENT:].reshape(obs.shape[:-1] + (self.history_length, PAIR))
        latent = self.adapter.apply(params["adapter"], history)
        return self.teacher.apply(
            params["teacher"], obs[..., :CURRENT], latent, method=self.teacher.act_with_latent
        )


class RMAState(NamedTuple):
    env_state: Any
    obs: Any
    obs_history: Any
    dynamics_params: Any
    obs_delay_steps: Any
    previous_action: Any
    adaptation_history: Any


class RMAEnv:
    """Clean reference observations with causal history;critic raw inputs121."""

    def __init__(
        self, native, mode, *, physical_context=False, vehicle_response_context=False, history_length=HISTORY
    ):
        if mode not in ("teacher", "student") or (
            native.actor_observation_size,
            native.value_observation_size,
        ) != (96, 120):
            raise ValueError("Clean96/120 observation contract required")
        self.native, self.mode = native, mode
        self.physical_context = bool(physical_context)
        self.vehicle_response_context = bool(vehicle_response_context)
        if self.vehicle_response_context and not self.physical_context:
            raise ValueError("Vehicle response context requires physical_context")
        self.history_length = validate_history_length(history_length)
        self.context_dimension = LATENT
        self.factor_dimension = PHYSICAL_CONTEXT_DIMENSIONS[self.physical_context + self.vehicle_response_context]
        self.actor_observation_size = CURRENT + (
            self.factor_dimension if mode == "teacher" else self.history_length * PAIR
        )
        self.observation_size = self.actor_observation_size
        self.value_observation_size = 121

    def __getattr__(self, name):
        return getattr(self.native, name)

    def normalize_parameters(self, values):
        return 2 * (values - self.domain_spec.low) / (self.domain_spec.high - self.domain_spec.low) - 1

    def context_factors(self, state):
        """Pre-action targets; fixed nominal scales introduce no extra DR inputs."""
        dr = self.normalize_parameters(state.dynamics_params)
        if not self.physical_context:
            return dr
        fields = [dr, vehicle_context(state.env_state.x, self.domain_spec.nominal_params)]
        if self.vehicle_response_context:
            fields.append(state.obs["vehicle_response"])
        return jnp.concatenate(fields, axis=-1)

    def wrap(self, inner, previous=None, history=None, response=None):
        shape = inner.obs["actor_obs"].shape[:-1]
        if previous is None:
            previous = jnp.zeros(shape + (2,), jnp.float32)
        if history is None:
            history = jnp.zeros(shape + (self.history_length, PAIR), jnp.float32)
        if self.vehicle_response_context:
            if response is None:
                response = jnp.zeros(shape + (len(VEHICLE_RESPONSE_FIELDS),), inner.env_state.x.dtype)
            inner = inner._replace(obs=dict(inner.obs, vehicle_response=response))
        current = jnp.concatenate([inner.obs["actor_obs"], previous], axis=-1)
        extra = self.context_factors(inner) if self.mode == "teacher" else history.reshape(shape + (-1,))
        # Retain the historical always-zero clock feature;no new information.
        value = jnp.concatenate([inner.obs["value_obs"], jnp.zeros(shape + (1,), jnp.float32)], axis=-1)
        obs = dict(inner.obs, actor_obs=jnp.concatenate([current, extra], axis=-1), value_obs=value)
        return RMAState(
            inner.env_state,
            obs,
            inner.obs_history,
            inner.dynamics_params,
            inner.obs_delay_steps,
            previous,
            history,
        )

    def unwrap(self, state):
        from icrl_bench.env.wrappers import AdvEnvState

        obs = dict(
            state.obs,
            actor_obs=state.obs["actor_obs"][..., :BASE],
            value_obs=state.obs["value_obs"][..., :120],
        )
        obs.pop("vehicle_response", None)
        return AdvEnvState(
            state.env_state, obs, state.obs_history, state.dynamics_params, state.obs_delay_steps
        )

    def reset(self, key, dynamics_params=None):
        return self.wrap(self.native.reset(key, dynamics_params))

    def with_dynamics_params(self, state, dynamics_params):
        inner = self.native.with_dynamics_params(self.unwrap(state), dynamics_params)
        return self.wrap(inner, state.previous_action, state.adaptation_history, state.obs.get("vehicle_response"))

    def step(self, state, action, key=None):
        inner, out = self.native.step(self.unwrap(state), action, key)
        pair = jnp.concatenate([state.obs["actor_obs"][..., :FRAME], action], axis=-1)
        history = jnp.concatenate([state.adaptation_history[..., 1:, :], pair[..., None, :]], axis=-2)
        reset = out.done if self.auto_reset and key is not None else jnp.zeros_like(out.done)
        history = jnp.where(reset[..., None, None], 0.0, history)
        previous = jnp.where(reset[..., None], 0.0, action)
        response = None
        if self.vehicle_response_context:
            substeps = jnp.maximum(1, inner.env_state.step_count - state.env_state.step_count)
            elapsed = self.native.env.timestep * substeps
            response = vehicle_response(state.env_state.x, inner.env_state.x, elapsed)
            response = jnp.where(reset[..., None], 0.0, response)
        return self.wrap(inner, previous, history, response), out
