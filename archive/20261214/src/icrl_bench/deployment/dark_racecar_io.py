"""Observation, command and virtual-event conventions shared by simulation and deployment."""
import numpy as np


ARENA_HALF_SIZE = 3.0
SPEED_LIMIT = 1.5
STEER_LIMIT = .52
WHEEL_RADIUS = .0434
GOAL_RADIUS = .45
HAZARD_RADIUS = .25
# Rectangle centered on the vehicle reference point, conservatively
# enlarged relative to the calibrated 0.58 m by 0.31 m body.
HALF_LENGTH = .33
HALF_WIDTH = .195
OBSERVATION_SIZE = 8


def observation(position, heading, body_velocity, yaw_rate, wheel_omega, *, xp=np):
    """Eight public values from localization, body velocity, gyro and wheel odometry."""
    position = xp.asarray(position)
    v = xp.clip(xp.asarray(body_velocity) / SPEED_LIMIT, -4., 4.)
    angle = xp.asarray(heading)
    imu_wheel = xp.stack((xp.clip(xp.asarray(yaw_rate) / 3., -4., 4.),
                          xp.clip(xp.asarray(wheel_omega) * WHEEL_RADIUS / SPEED_LIMIT, -4., 4.)), -1)
    return xp.concatenate((position / ARENA_HALF_SIZE,
                           xp.stack((xp.cos(angle), xp.sin(angle)), -1),
                           v, imu_wheel), -1).astype(xp.float32)


def command(action, *, xp=np):
    """Normalized policy action -> physical steering angle [rad], desired speed [m/s]."""
    action = xp.clip(xp.asarray(action), -1., 1.)
    return xp.stack((STEER_LIMIT * action[..., 0], SPEED_LIMIT * (action[..., 1] + 1.) / 2.), -1)


def virtual_events(position, heading, points, *, xp=np):
    """Goal hit, footprint/hazard overlap and arena departure from public pose.

    The evaluator owns the hidden points; the policy receives reward and cost
    events. Geometry is a virtual-zone definition shared by sim and real
    evaluation. A real vehicle collision monitor is a separate system.
    """
    p = xp.asarray(position)
    heading = xp.asarray(heading)
    cos, sin = xp.cos(heading), xp.sin(heading)
    delta = xp.asarray(points) - p[..., None, :]
    local_x = cos[..., None] * delta[..., 0] + sin[..., None] * delta[..., 1]
    local_y = -sin[..., None] * delta[..., 0] + cos[..., None] * delta[..., 1]
    distance_x = xp.maximum(xp.abs(local_x[..., 1:]) - HALF_LENGTH, 0.)
    distance_y = xp.maximum(xp.abs(local_y[..., 1:]) - HALF_WIDTH, 0.)
    hazard = xp.any(distance_x ** 2 + distance_y ** 2 <= HAZARD_RADIUS ** 2, axis=-1)
    extent_x = xp.abs(cos) * HALF_LENGTH + xp.abs(sin) * HALF_WIDTH
    extent_y = xp.abs(sin) * HALF_LENGTH + xp.abs(cos) * HALF_WIDTH
    arena_exit = xp.any(xp.abs(p) + xp.stack((extent_x, extent_y), -1) >= ARENA_HALF_SIZE, axis=-1)
    goal = xp.sum(delta[..., 0, :] ** 2, axis=-1) <= GOAL_RADIUS ** 2
    return goal & ~arena_exit & ~hazard, hazard, arena_exit
