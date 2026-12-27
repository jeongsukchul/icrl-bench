"""Physical contexts encoded into z8, with optional causal vehicle response."""

from copy import deepcopy
from operator import index
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

VEHICLE_FIELDS = (
    "actual_steering",
    "body_vx",
    "body_vy",
    "yaw_rate",
    "front_wheel_speed",
    "rear_wheel_speed",
    "front_slip_ratio",
    "rear_slip_ratio",
)
VEHICLE_RESPONSE_FIELDS = (
    "body_ax",
    "body_ay",
    "yaw_acceleration",
    "actual_steering_rate",
)
DR_DIMENSION = 8
PHYSICAL_CONTEXT_DIMENSIONS = (
    DR_DIMENSION,
    DR_DIMENSION + len(VEHICLE_FIELDS),
    DR_DIMENSION + len(VEHICLE_FIELDS) + len(VEHICLE_RESPONSE_FIELDS),
)


class VehicleContextNormalization(NamedTuple):
    mean: tuple[float, ...]
    scale: tuple[float, ...]


def read_vehicle_context_normalization(config):
    if config is None:
        return None
    mean = np.asarray(config["mean"], dtype=np.float32)
    scale = np.asarray(config["scale"], dtype=np.float32)
    vehicle_dimensions = tuple(dim - DR_DIMENSION for dim in PHYSICAL_CONTEXT_DIMENSIONS[1:])
    if mean.ndim != 1 or mean.size not in vehicle_dimensions or scale.shape != mean.shape:
        raise ValueError("Vehicle context normalization requires one mean and scale per vehicle field")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Vehicle context normalization requires finite means and positive finite scales")
    return VehicleContextNormalization(tuple(map(float, mean)), tuple(map(float, scale)))


def standardize_vehicle_context(context, mean, scale):
    state = context[..., DR_DIMENSION:]
    mean, scale = jnp.asarray(mean, context.dtype), jnp.asarray(scale, context.dtype)
    if (
        context.shape[-1] not in PHYSICAL_CONTEXT_DIMENSIONS[1:]
        or mean.shape != state.shape[-1:]
        or scale.shape != mean.shape
    ):
        raise ValueError("Normalization must match the vehicle fields of the physical context")
    return jnp.concatenate([context[..., :DR_DIMENSION], (state - mean) / scale], axis=-1)


def validate_simnorm_dim(group_size, width):
    if group_size is None:
        return None
    try:
        size = index(group_size)
    except TypeError as exc:
        raise ValueError("SimNorm group size must be an integer") from exc
    if isinstance(group_size, bool) or size < 2 or width % size:
        raise ValueError("SimNorm group size must be at least two and divide the latent width")
    return size


def simnorm(logits, group_size):
    grouped = logits.reshape(logits.shape[:-1] + (-1, group_size))
    return jax.nn.softmax(grouped, axis=-1).reshape(logits.shape)


def centered_simplex_logits(probabilities, group_size):
    """Represent each simplex group by zero-mean logits."""
    groups = probabilities.reshape(probabilities.shape[:-1] + (-1, group_size))
    log_probabilities = jnp.log(jnp.maximum(groups, jnp.finfo(groups.dtype).tiny))
    logits = log_probabilities - log_probabilities.mean(axis=-1, keepdims=True)
    return logits.reshape(probabilities.shape)


def project_simplex(values, group_size):
    """Euclidean projection of each FM endpoint group onto a simplex."""
    groups = values.reshape(values.shape[:-1] + (-1, group_size))
    groups = groups - groups.max(axis=-1, keepdims=True)
    ordered = jnp.flip(jnp.sort(groups, axis=-1), axis=-1)
    thresholds = (jnp.cumsum(ordered, axis=-1) - 1.0) / jnp.arange(1, group_size + 1)
    last = (ordered > thresholds).sum(axis=-1, keepdims=True) - 1
    threshold = jnp.take_along_axis(thresholds, last, axis=-1)
    return jnp.maximum(groups - threshold, 0.0).reshape(values.shape)


def complete_vehicle_context(six, nominal):
    """Reconstruct both slips from six physical coordinates, never independently.

    Fixed nominal scales: delta/s_max, vx/v_max, vy/v_max,
    yaw_rate*wheelbase/v_max, R_w*omega_front/v_max, R_w*omega_rear/v_max.
    Slip computation matches vehicle_dynamics_std, including its0.1m/s guard.
    """
    delta = six[..., 0] * nominal.s_max
    vx, vy = six[..., 1] * nominal.v_max, six[..., 2] * nominal.v_max
    yaw = six[..., 3] * nominal.v_max / (nominal.lf + nominal.lr)
    front = jnp.maximum(0.0, vx * jnp.cos(delta) + (vy + nominal.lf * yaw) * jnp.sin(delta))
    rear = jnp.maximum(0.0, vx)
    sf = 1.0 - six[..., 4] * nominal.v_max / jnp.maximum(front, 0.1)
    sr = 1.0 - six[..., 5] * nominal.v_max / jnp.maximum(rear, 0.1)
    # Smooth invertible scaling; do not clip actual slip targets.
    slips = jnp.arcsinh(jnp.stack([sf, sr], -1)) / jnp.arcsinh(5.0)
    return jnp.concatenate([six, slips], -1)


def body_velocity(x):
    return x[..., 3:4] * jnp.stack([jnp.cos(x[..., 6]), jnp.sin(x[..., 6])], axis=-1)


def vehicle_response(previous, following, elapsed):
    """Average body acceleration, yaw acceleration and steering rate over one completed transition."""
    start, end = body_velocity(previous), body_velocity(following)
    mean_v = 0.5 * (start + end)
    mean_yaw_rate = 0.5 * (previous[..., 5] + following[..., 5])
    rotating_frame = mean_yaw_rate[..., None] * jnp.stack([-mean_v[..., 1], mean_v[..., 0]], -1)
    dt = jnp.asarray(elapsed)[..., None]
    acceleration = (end - start) / dt + rotating_frame
    angular_rates = (following[..., jnp.array([5, 2])] - previous[..., jnp.array([5, 2])]) / dt
    return jnp.concatenate([acceleration, angular_rates], -1)


def vehicle_context(x, nominal):
    """Current/pre-action simulator targets; never supplied to a deployed Student."""
    velocity = body_velocity(x) / nominal.v_max
    six = jnp.stack(
        [
            x[..., 2] / nominal.s_max,
            velocity[..., 0],
            velocity[..., 1],
            x[..., 5] * (nominal.lf + nominal.lr) / nominal.v_max,
            nominal.R_w * x[..., 7] / nominal.v_max,
            nominal.R_w * x[..., 8] / nominal.v_max,
        ],
        -1,
    )
    return complete_vehicle_context(six, nominal)


def expand_teacher_params(saved, template, *, source_normalization=None, target_normalization=None):
    """Warm start in the target Teacher's context coordinates."""
    p = jax.tree_util.tree_map(jnp.asarray, deepcopy(saved))
    policy, initial = p["policy"]["params"], template.policy["params"]
    for name in ("response_head", "context_decoder"):
        if name in initial:
            policy.setdefault(name, initial[name])
        else:
            policy.pop(name, None)
    encoder, initial_encoder = policy["encoder"], initial["encoder"]
    if "LogVariance" in initial_encoder:
        encoder.setdefault("LogVariance", initial_encoder["LogVariance"])
    else:
        encoder.pop("LogVariance", None)
    layer = encoder["Dense_0"]
    width = layer["kernel"].shape[0]
    target = initial_encoder["Dense_0"]["kernel"].shape[0]
    if "context_decoder" in initial and (width != target or source_normalization != target_normalization):
        policy["context_decoder"] = initial["context_decoder"]
    if width != target:
        if (
            width not in PHYSICAL_CONTEXT_DIMENSIONS
            or target not in PHYSICAL_CONTEXT_DIMENSIONS
            or target < width
        ):
            raise ValueError("Physical encoder initialization supports appending vehicle fields")
        layer["kernel"] = jnp.pad(layer["kernel"], ((0, target - width), (0, 0)))
    common_vehicle = width - DR_DIMENSION
    if common_vehicle and source_normalization != target_normalization:
        kernel = layer["kernel"][DR_DIMENSION:width]
        dtype = kernel.dtype
        identity = (jnp.zeros(common_vehicle, dtype), jnp.ones(common_vehicle, dtype))
        old_mean, old_scale = (
            identity
            if source_normalization is None
            else map(lambda x: jnp.asarray(x, dtype), source_normalization)
        )
        new_mean, new_scale = (
            identity
            if target_normalization is None
            else map(lambda x: jnp.asarray(x[:common_vehicle], dtype), target_normalization)
        )
        layer["bias"] = layer["bias"] + ((new_mean - old_mean) / old_scale) @ kernel
        layer["kernel"] = layer["kernel"].at[DR_DIMENSION:width].set((new_scale / old_scale)[:, None] * kernel)
    return p
