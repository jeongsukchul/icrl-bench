"""Training-only targets that make the physical context useful for vehicle control."""

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn

from icrl_bench.rma.context import VEHICLE_FIELDS

STEERING = 8 + VEHICLE_FIELDS.index("actual_steering")
VX = 8 + VEHICLE_FIELDS.index("body_vx")
FRONT = 8 + VEHICLE_FIELDS.index("front_wheel_speed")
REAR = 8 + VEHICLE_FIELDS.index("rear_wheel_speed")
SLIP = 8 + VEHICLE_FIELDS.index("front_slip_ratio")


class ContextResponse(nn.Module):
    """Predict current hidden state from z, then action-conditioned response."""

    @nn.compact
    def __call__(self, latent, frame, action):
        hidden = nn.Dense(2, name="hidden_state")(nn.elu(nn.Dense(64)(latent)))
        response = jnp.concatenate([frame, action, latent], -1)
        response = nn.elu(nn.Dense(64)(response))
        response = nn.Dense(3, name="response")(nn.elu(nn.Dense(64)(response)))
        return hidden, response


def context_response_loss(params, policy, data, *, min_slip_speed):
    """Use the pre-action physical context and predict selected vehicle-state changes."""
    c = data.observation["critic_factors"]
    following = data.next_observation["critic_factors"]
    frame = data.observation["actor_obs"][..., :16]
    hidden, response = policy.apply(params, c, frame, data.action, method=policy.predict_context_response)

    # Coordinates are already scaled in vehicle_context. These fixed scales
    # balance the typical magnitudes of the normalized targets.
    hidden_scale = jnp.asarray([0.35, 0.025], c.dtype)
    response_scale = jnp.asarray([0.05, 0.025, 0.025], c.dtype)
    hidden_target = jnp.stack([c[..., STEERING], c[..., FRONT] - c[..., REAR]], -1)
    current = c[..., jnp.array([STEERING, SLIP, SLIP + 1])]
    final = following[..., jnp.array([STEERING, SLIP, SLIP + 1])]
    continuous = (data.discount > 0) & (data.extras["state_extras"]["truncation"] == 0)
    rolling = (c[..., VX] > min_slip_speed) & (following[..., VX] > min_slip_speed)
    valid = jnp.stack([continuous, continuous & rolling, continuous & rolling], -1)
    delta = jnp.where(valid, final - current, 0.0)
    error = jnp.where(valid, response - jax.lax.stop_gradient(delta / response_scale), 0.0)
    hidden_error = hidden - jax.lax.stop_gradient(hidden_target / hidden_scale)
    response_mse = jnp.square(error * response_scale).sum(0) / jnp.maximum(valid.sum(0), 1)

    response_loss = optax.huber_loss(error).sum() / jnp.maximum(valid.sum(), 1)
    hidden_loss = optax.huber_loss(hidden_error).mean()
    return response_loss + 0.5 * hidden_loss, {
        "context/response_loss": response_loss,
        "context/hidden_state_loss": hidden_loss,
        "context/steering_change_rmse": jnp.sqrt(response_mse[0]),
        "context/slip_change_rmse": jnp.sqrt(response_mse[1:].mean()),
        "context/hidden_steering_rmse": jnp.sqrt(jnp.square(hidden_error[..., 0] * hidden_scale[0]).mean()),
        "context/hidden_wheel_difference_rmse": jnp.sqrt(
            jnp.square(hidden_error[..., 1] * hidden_scale[1]).mean()
        ),
        "context/response_valid_fraction": valid.mean(),
    }
