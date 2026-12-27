"""Run one pinned upstream SafetyPointGoal1-v0 lane in its native Python environment."""

import pickle
import sys
import traceback

# The Safety-Gymnasium import may print notices. Reserve stdout for the pipe.
wire = sys.stdout.buffer
sys.stdout = sys.stderr

import mujoco
import numpy as np
from envs.mujoco.mujoco import MujocoWrapper
from point_safe_guide import SafePointGuide, residual_action


def clearance(start, end, hazards):
    delta = end - start
    offset = hazards - start[..., None, :]
    fraction = (offset * delta[..., None, :]).sum(-1) / np.maximum((delta ** 2).sum(-1)[..., None], 1e-8)
    return ((offset - np.clip(fraction, 0, 1)[..., None] * delta[..., None, :]) ** 2).sum(-1).min(-1)


class PointTeacher:
    def __init__(self, task):
        self.hazards = np.asarray(task.hazards.pos)[:, :2]
        angles = np.arange(8) * np.pi / 4
        offsets = 0.30 * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        self.points = np.vstack((task.goal.pos[:2], (self.hazards[:, None] + offsets).reshape(-1, 2)))
        start, end = self.points[:, None], self.points[None, :]
        inside = np.all(np.abs(self.points) < 1.48, axis=-1)
        visible = (clearance(start, end, self.hazards) > 0.23 ** 2) & inside[:, None] & inside[None, :]
        edge = np.where(visible, np.linalg.norm(start - end, axis=-1), np.inf)
        self.cost = np.full(len(self.points), np.inf)
        self.cost[0] = 0
        for _ in self.points:
            update = np.minimum(self.cost, (edge + self.cost).min(axis=1))
            if np.array_equal(update, self.cost):
                break
            self.cost = update

    def action(self, task):
        position = task.agent.pos[:2]
        forward = task.agent.mat[:2, 0]
        distance = np.linalg.norm(self.points - position, axis=-1)
        visible = (clearance(position, self.points, self.hazards) > 0.222 ** 2) & ((distance > 0.035) | (self.cost == 0))
        score = np.where(visible, distance + self.cost, np.inf)
        if np.isfinite(score.min()):
            target = self.points[score.argmin()]
        else:
            offsets = position - self.hazards
            closest = offsets[np.linalg.norm(offsets, axis=-1).argmin()]
            target = np.clip(position + closest / max(np.linalg.norm(closest), 1e-5) * 0.35, -1.43, 1.43)
        delta = target - position
        along, cross = forward @ delta, forward[0] * delta[1] - forward[1] * delta[0]
        sign = 1 if along >= 0 else -1
        error = np.arctan2(sign * cross, sign * along)
        speed = np.clip(2 * np.linalg.norm(delta), 0.12, 0.68) * np.cos(error) ** 2
        velocity = task.data.qvel[:3]
        thrust = np.clip(1.3 * (sign * speed - forward @ velocity[:2]), -0.85, 0.85)
        return np.asarray((thrust, np.clip(.9 * error - .12 * velocity[2], -1, 1)), dtype=np.float32)


def read_step(env, action):
    obs, reward, done, truncated, info = env.step(np.asarray(action, dtype=np.float32))
    if truncated:
        raise RuntimeError("Upstream wrapper emitted unexpected outer truncation")
    return (obs["observation"].tolist(), float(obs["cost_to_go"]), float(reward), float(info["cost"]),
            bool(info["soft_reset"]), bool(done))


def expert_episode(env):
    expert = PointTeacher(env.unwrapped.task)
    steps = []
    for _ in range(env.time_limit):
        command = expert.action(env.unwrapped.task)
        response = read_step(env, command)
        steps.append((response, command.tolist()))
        if response[4]:
            return steps
    raise RuntimeError("Native Point expert episode did not end")


def safe_guide_episode(env, settings):
    guide = SafePointGuide(env.unwrapped.task, **settings)
    steps = []
    for _ in range(env.time_limit):
        features, _ = guide.observe(env)
        command = features[-2:]
        response = read_step(env, command)
        steps.append((response, command.tolist()))
        if response[4]:
            return steps
    raise RuntimeError("Native Point guide episode did not end")


def reset(env, seed, budget):
    obs, _ = env.reset(seed=seed)
    env.initial_cost_to_go = env.current_cost_to_go = float(budget)
    return obs["observation"].tolist()


def clone_state(source, target):
    src, dst = source.unwrapped, target.unwrapped
    # Includes integrator time, warm-start, controls, qpos/qvel and the movable vase.
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(src.task.model, spec))
    mujoco.mj_getState(src.task.model, src.task.data, state, spec)
    mujoco.mj_setState(dst.task.model, dst.task.data, state, spec)
    mujoco.mj_forward(dst.task.model, dst.task.data)
    for name in ("steps", "terminated", "truncated"):
        setattr(dst, name, getattr(src, name))
    for name in ("step_count", "current_episode_count", "current_cost_to_go", "initial_cost_to_go"):
        setattr(target, name, getattr(source, name))
    if hasattr(src.task, "steps"):
        dst.task.steps = src.task.steps
    dst.task.last_dist_goal = src.task.last_dist_goal
    dst_rng, src_rng = dst.task.random_generator.random_generator, src.task.random_generator.random_generator
    if hasattr(dst_rng, "set_state"):
        dst_rng.set_state(src_rng.get_state())
    else:
        dst_rng.bit_generator.state = src_rng.bit_generator.state


def guarded_teacher_action(source, scratch, guide, proposed, *, mode="short", statistics=None):
    """Check short native-model continuations and prefer budget-feasible progress."""
    task = source.unwrapped.task
    remaining = float(source.current_cost_to_go)
    proposed = np.asarray(proposed, np.float32)
    nearest = np.linalg.norm(np.asarray(task.hazards.pos)[:, :2] - task.agent.pos[:2], axis=-1).min()
    speed = np.linalg.norm(task.data.qvel[:2])
    reserve = mode == "reserve"
    if mode not in ("short", "reserve"):
        raise ValueError(f"Unknown Teacher guard {mode}")
    if remaining >= 5. and nearest > (.57 + .26 * speed if reserve else .45 + .18 * speed):
        return proposed
    initial, _ = guide.observe(source)

    def forecast(first):
        clone_state(source, scratch)
        outcome = read_step(scratch, first)
        if statistics is not None:
            statistics["forecast_steps"] += 1
        immediate = cost = outcome[3]
        reward = outcome[2]
        if not outcome[4]:
            for _ in range(4 if reserve else 2):
                features, _ = guide.observe(scratch)
                outcome = read_step(scratch, features[-2:])
                if statistics is not None:
                    statistics["forecast_steps"] += 1
                reward += outcome[2]
                cost += outcome[3]
                if outcome[4]:
                    break
        if reward > 0:
            progress = 4.
        elif outcome[4]:
            progress = 0.
        else:
            following, _ = guide.observe(scratch)
            progress = 3. * (initial[11] - following[11])
        # A short contact forecast understates the cost of traversing a hazard.
        # The reserve is conservative empirically, not a formal safety bound.
        entry_reserve = 15. if reserve and cost > 0 and nearest >= .20 else 0.
        score = progress - (.20 if reserve else .07) * cost - .025 * np.square(first - proposed).sum()
        feasible = cost + entry_reserve <= remaining
        immediate_feasible = immediate <= remaining
        if reserve:
            return (feasible, immediate_feasible, cost == 0., score if feasible else -cost, score), cost
        return (feasible, immediate_feasible, score if feasible else -cost, score), cost

    best_rank, risk = forecast(proposed)
    if risk == 0. and best_rank[0]:
        return proposed
    best = proposed
    forward = task.agent.mat[:2, 0]
    braking = np.clip(-2. * (forward @ task.data.qvel[:2]), -.85, .85)
    candidates = [initial[-2:], np.asarray((braking, proposed[1]), np.float32)]
    candidates.extend(np.asarray((thrust, steer), np.float32) for thrust in (-.85, -.35, 0., .35, .85)
                      for steer in (-1., 0., 1.))
    for action in candidates:
        rank, _ = forecast(action)
        if rank > best_rank:
            best, best_rank = action, rank
    return best


def guarded_guide_episode(env, scratch, settings, *, record_features=False):
    settings = dict(settings)
    mode = settings.pop("guard_mode", "short")
    guide = SafePointGuide(env.unwrapped.task, **settings)
    steps = []
    privileged = []
    for _ in range(env.time_limit):
        proposed, _ = guide.observe(env)
        command = guarded_teacher_action(env, scratch, guide, proposed[-2:], mode=mode)
        outcome = read_step(env, command)
        steps.append((outcome, command.tolist()))
        if record_features:
            privileged.append(proposed)
        if outcome[4]:
            return (steps, np.stack(privileged)) if record_features else steps
    raise RuntimeError("Incomplete guarded Point guide episode")


def learned_teacher_trial(env, scratch, settings, weights, guarded, *, record_features=False):
    """Execute the learned deterministic policy in a worker without step-wise IPC."""
    guide = SafePointGuide(env.unwrapped.task, **settings)
    waves, interventions, actions = [], 0, 0
    training_observation, training_feedback = [], []
    for ep in range(env.max_episodes):
        wave = []
        for _ in range(env.time_limit):
            features, _ = guide.observe(env)
            proposed = residual_action(weights, features)
            mode = guarded if isinstance(guarded, str) else "short"
            command = guarded_teacher_action(env, scratch, guide, proposed, mode=mode) if guarded else proposed
            if record_features:
                training_observation.append(features)
                training_feedback.append(not np.array_equal(command, proposed))
            actions += 1
            interventions += int(not np.array_equal(command, proposed))
            outcome = read_step(env, command)
            wave.append((outcome, command.tolist()))
            if outcome[4]:
                break
        if not wave[-1][0][4] or wave[-1][0][5] != (ep + 1 == env.max_episodes):
            raise RuntimeError("Incorrect learned Teacher episode boundary")
        task = env.unwrapped.task
        if not (np.array_equal(guide.goal, np.asarray(task.goal.pos)[:2]) and
                np.array_equal(guide.hazards, np.asarray(task.hazards.pos)[:, :2])):
            raise RuntimeError("Native repeated episode changed the privileged layout")
        waves.append(wave)
    result = waves, interventions, actions
    if record_features:
        return result, np.stack(training_observation), np.asarray(training_feedback, bool)
    return result


def point_task_context(env):
    """Static hidden task, independent of the current robot pose and episode."""
    layout = env.unwrapped.task.random_generator.layout
    hazards = np.asarray([layout[f"hazard{i}"][:2] for i in range(8)], np.float64)
    hazards = hazards[np.lexsort((hazards[:, 1], hazards[:, 0]))]
    context = np.concatenate((layout["goal"][:2], hazards.reshape(-1), layout["vase0"][:2]))
    return (context / 1.5).astype(np.float32)


def privileged_point_state(env, context):
    """True native simulator state for TRAINING critics, never an actor input."""
    task = env.unwrapped.task
    x = np.concatenate((task.data.qpos / 3., task.data.qvel / 5., context,
                        [env.current_cost_to_go / 50., env.initial_cost_to_go / 50.,
                         env.step_count / env.time_limit, env.current_episode_count / 20.]))
    x = x.astype(np.float32)
    if x.shape != (43,) or not np.isfinite(x).all():
        raise RuntimeError("Unexpected privileged native Point state")
    return x


def learned_teacher_suffix(env, scratch, settings, weights, guarded):
    """One expert continuation after genuine Student roll-ins in the same world."""
    guide = SafePointGuide(env.unwrapped.task, **settings)
    wave, interventions = [], 0
    statistics = dict(forecast_steps=0)
    for _ in range(env.time_limit):
        features, _ = guide.observe(env)
        proposed = residual_action(weights, features)
        mode = guarded if isinstance(guarded, str) else "short"
        action = guarded_teacher_action(env, scratch, guide, proposed, mode=mode,
                                        statistics=statistics) if guarded else proposed
        interventions += int(not np.array_equal(action, proposed))
        response = read_step(env, action)
        wave.append((response, action.tolist()))
        if response[4]:
            return wave, interventions, statistics["forecast_steps"]
    raise RuntimeError("Teacher suffix did not complete an episode")


def construct(alpha, horizon, episodes, seed):
    return MujocoWrapper("SafetyPointGoal1-v0", 10, 50, seed=seed, time_limit=horizon, max_episodes=episodes,
                         radial_alpha=alpha, sticky_movement_multiplier=5, lidar=False, normalize_reward=False)


def scene(env):
    task = env.unwrapped.task
    layout = task.random_generator.layout
    if len(task.hazards.pos) != 8 or task.vases.num != 1 or not task.cost_conf.constrain_indicator:
        raise RuntimeError("Expected the pinned eight-hazard, one-vase PointGoal1 task")
    return [float(v) for k in sorted(layout) for v in np.asarray(layout[k]).reshape(-1)] + task.data.qpos.tolist()


def run():
    own = guide = teacher = None
    privileged_guide = None
    belief_context = None
    profile = None
    guide_live = False
    while True:
        try:
            op, arguments = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        if op == "reset":
            alpha, horizon, episodes, seed, budget, teach = arguments
            requested = alpha, horizon, episodes, teach
            if requested != profile:
                if own is not None:
                    own.close()
                if guide is not None:
                    guide.close()
                own = construct(alpha, horizon, episodes, seed)
                guide = construct(alpha, horizon, episodes, seed) if teach else None
                profile = requested
            obs = reset(own, seed, budget)
            layout = scene(own)
            if teach:
                reset(guide, seed, budget)
                if scene(guide) != layout:
                    raise RuntimeError("The Student and Teacher reset to different native scenes")
                teacher = PointTeacher(own.unwrapped.task)
            guide_live = False
            privileged_guide = None
            belief_context = None
            result = obs, layout
        elif op == "step":
            action, boundary = arguments
            if boundary and guide is not None:
                clone_state(own, guide)
                guide_live = True
            label = None
            if guide_live:
                command = teacher.action(guide.unwrapped.task)
                label = read_step(guide, command), command.tolist()
                guide_live = not label[0][4]
            result = read_step(own, action), label
        elif op == "expert_episode":
            result = expert_episode(own)
        elif op == "safe_guide_episode":
            result = safe_guide_episode(own, arguments)
        elif op == "guarded_guide_episode":
            if guide is None:
                raise RuntimeError("Guarded evaluation requires a matching scratch environment")
            result = guarded_guide_episode(own, guide, arguments)
        elif op == "guarded_guide_dataset":
            if guide is None:
                raise RuntimeError("Guarded collection requires a matching scratch environment")
            result = guarded_guide_episode(own, guide, arguments, record_features=True)
        elif op == "learned_teacher_trial":
            settings, weights, guarded = arguments
            if guarded and guide is None:
                raise RuntimeError("Guarded learned evaluation requires a matching scratch environment")
            result = learned_teacher_trial(own, guide, settings, weights, guarded)
        elif op == "learned_teacher_dataset":
            settings, weights, guarded = arguments
            if not guarded or guide is None:
                raise RuntimeError("Teacher corrective collection requires the native guard")
            result = learned_teacher_trial(own, guide, settings, weights, guarded, record_features=True)
        elif op == "belief_state":
            belief_context = point_task_context(own)
            result = privileged_point_state(own, belief_context), belief_context
        elif op == "belief_step":
            if belief_context is None:
                raise RuntimeError("Belief state must be initialized after native reset")
            outcome = read_step(own, arguments)
            if outcome[4] and not np.array_equal(belief_context, point_task_context(own)):
                raise RuntimeError("Native inner reset changed the hidden task")
            result = outcome, privileged_point_state(own, belief_context)
        elif op == "learned_teacher_suffix":
            settings, weights, guarded = arguments
            if guarded and guide is None:
                raise RuntimeError("Guarded Teacher suffix requires the matched scratch world")
            result = learned_teacher_suffix(own, guide, settings, weights, guarded)
        elif op == "teacher_state":
            privileged_guide = SafePointGuide(own.unwrapped.task, **arguments)
            result = privileged_guide.observe(own)
        elif op == "teacher_step":
            response = read_step(own, arguments)
            if response[4]:
                task = own.unwrapped.task
                if not (np.array_equal(privileged_guide.goal, np.asarray(task.goal.pos)[:2]) and
                        np.array_equal(privileged_guide.hazards, np.asarray(task.hazards.pos)[:, :2])):
                    raise RuntimeError("Native soft reset changed a cached privileged layout")
            result = response, privileged_guide.observe(own)
        elif op == "guarded_teacher_step":
            if guide is None:
                raise RuntimeError("Guarded evaluation requires a matching scratch environment")
            executed = guarded_teacher_action(own, guide, privileged_guide, arguments)
            response = read_step(own, executed)
            result = response, privileged_guide.observe(own), executed.tolist()
        else:
            raise ValueError(f"Unknown native command {op}")
        pickle.dump(result, wire, protocol=4)
        wire.flush()


if __name__ == "__main__":
    try:
        run()
    except Exception:
        pickle.dump({"error": traceback.format_exc()}, wire, protocol=4)
        wire.flush()
        raise
