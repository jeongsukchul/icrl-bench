"""Privileged, budget-conditioned geometric prior for native Point teacher training."""

import numpy as np


FEATURES = 36
HAZARD_RADIUS = .20


def residual_action(weights, observation):
    """Float32 host inference for ResidualPolicy, used by the native evaluators."""
    x = np.asarray(observation, np.float32)
    for name in ("Dense_0", "Dense_1"):
        layer = weights[name]
        x = np.tanh(x @ layer["kernel"] + layer["bias"])
    layer = weights["Dense_2"]
    correction = np.float32(weights.get("_residual_limit", 1.2)) * np.tanh(x @ layer["kernel"] + layer["bias"])
    reference = np.arctanh(np.clip(observation[..., -2:], -.98, .98))
    return np.tanh(reference + correction).astype(np.float32)


def segment_distances(start, end, hazards):
    delta = end - start
    offset = hazards - start[..., None, :]
    fraction = (offset * delta[..., None, :]).sum(-1) / np.maximum((delta ** 2).sum(-1)[..., None], 1e-8)
    closest = offset - np.clip(fraction, 0., 1.)[..., None] * delta[..., None, :]
    return (closest ** 2).sum(-1)


class Roadmap:
    def __init__(self, goal, hazards, clearance):
        self.hazards, self.clearance = hazards, clearance
        angle = np.arange(12) * (2 * np.pi / 12)
        directions = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
        goals = np.vstack((goal, goal + .18 * directions))
        around = hazards[:, None] + (clearance + .055) * directions
        border = np.linspace(-1.45, 1.45, 7)
        edges = np.vstack((np.column_stack((border, np.full_like(border, 1.45))),
                           np.column_stack((border, np.full_like(border, -1.45))),
                           np.column_stack((np.full_like(border, 1.45), border)),
                           np.column_stack((np.full_like(border, -1.45), border))))
        points = np.vstack((goals, around.reshape(-1, 2), edges))
        allowed = (np.abs(points) < 1.49).all(axis=-1) & (np.linalg.norm(points[:, None] - hazards, axis=-1) >= clearance).all(axis=-1)
        self.goals = (np.arange(len(points)) < len(goals))[allowed]
        self.points = points[allowed]
        start, end = self.points[:, None], self.points[None, :]
        visible = (segment_distances(start, end, hazards) >= clearance ** 2).all(axis=-1)
        distance = np.where(visible, np.linalg.norm(end - start, axis=-1), np.inf)
        self.remaining = np.where(self.goals, 0., np.inf)
        for _ in self.points:
            update = np.minimum(self.remaining, (distance + self.remaining).min(axis=-1))
            if np.array_equal(update, self.remaining):
                break
            self.remaining = update

    def route(self, position):
        if not len(self.points):
            return None
        distance = np.linalg.norm(self.points - position, axis=-1)
        # If inside an inflated circle, allow a segment that moves out of it.
        initial = np.linalg.norm(position - self.hazards, axis=-1)
        radius = np.minimum(self.clearance, np.maximum(initial - 1e-6, 0.))
        visible = (segment_distances(position, self.points, self.hazards) >= radius ** 2).all(axis=-1)
        score = np.where(visible & ((distance > .035) | self.goals), distance + self.remaining, np.inf)
        index = int(np.argmin(score))
        if not np.isfinite(score[index]):
            return None
        return self.points[index], float(score[index])


class SafePointGuide:
    def __init__(self, task, clearance=.30, speed=.72):
        self.hazards = np.asarray(task.hazards.pos)[:, :2].copy()
        self.goal = np.asarray(task.goal.pos[:2]).copy()
        self.speed = float(speed)
        self.primary = Roadmap(self.goal, self.hazards, float(clearance))
        self.secondary = Roadmap(self.goal, self.hazards, max(.23, float(clearance) - .07))

    def observe(self, env):
        task = env.unwrapped.task
        position = task.agent.pos[:2]
        forward = task.agent.mat[:2, 0]
        rotation = np.column_stack((forward, (-forward[1], forward[0])))
        velocity = task.data.qvel[:3]
        budget, initial = float(env.current_cost_to_go), float(env.initial_cost_to_go)
        relative_hazards = self.hazards - position
        hazard_distance = np.linalg.norm(relative_hazards, axis=-1)
        nearest = float(hazard_distance.min())
        route = self.primary.route(position)
        if route is None and budget > max(5., .2 * initial):
            route = self.secondary.route(position)
        if route is None:
            away = -relative_hazards[hazard_distance.argmin()]
            target = np.clip(position + .4 * away / max(nearest, 1e-5), -1.43, 1.43)
            path_length = 3.
        else:
            target, path_length = route
        delta = target - position
        along, cross = delta @ rotation
        sign = 1. if along >= 0. else -1.
        error = np.arctan2(sign * cross, sign * along)
        speed_limit = min(self.speed, .22 + 3.5 * max(nearest - HAZARD_RADIUS, 0.))
        if nearest < HAZARD_RADIUS:
            speed_limit = min(self.speed, .65)
        speed = np.clip(2. * np.linalg.norm(delta), 0., speed_limit) * np.cos(error) ** 2
        thrust = np.clip(1.3 * (sign * speed - forward @ velocity[:2]), -.85, .85)
        command = np.asarray((thrust, np.clip(.9 * error - .12 * velocity[2], -1., 1.)), np.float32)
        vase = np.asarray(task.vases.pos)[0, :2]
        observation = np.concatenate((position / 1.5, forward, velocity[:2] @ rotation, velocity[2:3] / 2.,
                                      (self.goal - position) @ rotation / 1.5, delta @ rotation / 1.5,
                                      [min(path_length / 3., 2.)],
                                      (relative_hazards[np.argsort(hazard_distance)] @ rotation / 1.5).reshape(-1),
                                      (vase - position) @ rotation / 1.5,
                                      [budget / 50., np.clip(budget / initial, -3., 1.), initial / 50.,
                                       env.step_count / env.time_limit], command)).astype(np.float32)
        if observation.shape != (FEATURES,) or not np.isfinite(observation).all():
            raise RuntimeError("Invalid privileged Point observation")
        return observation, float(np.linalg.norm(self.goal - position))
