"""Compare the SCARED Goal1 task loop on CRAX MJX and native MuJoCo."""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

SEED = 42
FRAMES = 10
REPEATS = 5


def workload(robot, batch, decisions, action_scale):
    from icrl_bench.envs.scared import _robot_model, sample_goal_layouts

    rng = np.random.default_rng(SEED)
    groups = []
    count = 0
    while count < batch:
        group = sample_goal_layouts(rng, max(16, batch - count), -0.3, include_vase=True)
        # Keep goal distance away from the short timing window's small actions.
        group = group[np.linalg.norm(group[:, 0], axis=-1) >= 0.8]
        groups.append(group)
        count += len(group)
    layout = np.concatenate(groups)[:batch]
    budget = rng.uniform(10.0, 50.0, batch).astype(np.float32)
    half_actions = rng.uniform(-action_scale, action_scale, ((decisions + 1) // 2, batch, 2))
    actions = np.stack((half_actions, -half_actions), axis=1).reshape(-1, batch, 2)[:decisions]
    yaw = rng.uniform(-np.pi, np.pi, (batch, 2))
    model = _robot_model(robot)
    qpos = np.broadcast_to(model.qpos0, (batch, model.nq)).copy()
    vase = int(model.joint("vase").qposadr[0])
    qpos[:, vase : vase + 2] = layout[:, -1]
    qpos[:, vase + 3] = np.cos(yaw[:, 1] / 2)
    qpos[:, vase + 6] = np.sin(yaw[:, 1] / 2)
    if robot == "car":
        agent = int(model.joint("agent").qposadr[0])
        qpos[:, agent + 3] = np.cos(yaw[:, 0] / 2)
        qpos[:, agent + 6] = np.sin(yaw[:, 0] / 2)
    else:
        qpos[:, int(model.joint("z").qposadr[0])] = yaw[:, 0]
    return model, layout, budget, actions.astype(np.float32), qpos.astype(np.float32)


def set_solver(model, solver):
    if solver == "newton":
        model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        model.opt.iterations = 100
        model.opt.ls_iterations = 50


def mjx_bench(robot, batch, decisions, repeats, action_scale, solver, timing_lock):
    import jax
    import jax.numpy as jnp
    from crax.io import mjcf

    from icrl_bench.envs.crax.dark_env import State
    from icrl_bench.envs.scared import make_goal_env

    model, layout, budget, actions, qpos = workload(robot, batch, decisions, action_scale)
    task = make_goal_env(f"safe{robot}", episodes=1, horizon=decisions)
    if solver == "newton":
        set_solver(model, solver)
        task.sys = mjcf.load_model(model)
    device = jax.devices()[0]
    if device.platform != "gpu":
        raise RuntimeError(f"Expected a GPU, got {device}")
    layout, budget, actions, qpos = jax.device_put((layout, budget, actions, qpos))
    started = perf_counter()
    initialize = jax.jit(jax.vmap(lambda q: task._pipeline.init(task.sys, q, jnp.zeros(task.sys.nv))))
    home_spec = jax.eval_shape(initialize, qpos)
    init = initialize.lower(qpos).compile()
    init_compile = perf_counter() - started
    step = jax.vmap(task.step)

    @jax.jit
    def rollout(home, layout, budget, actions):
        zero = jnp.zeros(len(layout), dtype=jnp.int32)

        def advance(state, action):
            state, event = step(state, home, layout, budget, action)
            return state, (event.token[:, -task.observation_size :], event.reward, event.cost, event.valid)

        last, events = jax.lax.scan(advance, State(home, zero, zero, budget), actions)
        return events, last.physics.time, last.physics.qpos

    inputs = layout, budget, actions
    print(
        json.dumps(dict(stage="init_ready", robot=robot, batch=batch, init_compile_seconds=init_compile)),
        flush=True,
    )
    started = perf_counter()
    run = rollout.lower(home_spec, *inputs).compile()
    compile_seconds = perf_counter() - started
    print(
        json.dumps(dict(stage="jit_ready", robot=robot, batch=batch, compile_seconds=compile_seconds)),
        flush=True,
    )
    with timing_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = perf_counter()
        home = jax.block_until_ready(init(qpos))
        init_seconds = init_compile + perf_counter() - started
        events, final_time, final_qpos = jax.device_get(jax.block_until_ready(run(home, *inputs)))
        assert events[-1].sum() == batch * decisions and not events[1].any(), "Unexpected early goal"
        assert np.isfinite(events[0]).all(), "Non-finite observation"
        np.testing.assert_allclose(
            final_time, decisions * FRAMES * REPEATS * task.physics_timestep, atol=2e-4
        )
        times = []
        for _ in range(repeats):
            started = perf_counter()
            jax.block_until_ready(run(home, *inputs))
            times.append(perf_counter() - started)
    assert np.isfinite(final_qpos).all()
    return {
        "device": device.device_kind,
        "init_seconds": init_seconds,
        "compile_seconds": compile_seconds,
        "samples_seconds": times,
    }


def native_worker(work, robot, decisions, repeats, cpu, solver, barrier=None, queue=None):
    from icrl_bench.envs.scared import _robot_model

    os.sched_setaffinity(0, {cpu})
    layout, budget, actions, qpos = work
    model = _robot_model(robot)
    set_solver(model, solver)
    xy_index = int(model.joint("agent" if robot == "car" else "x").qposadr[0])
    agent_body = model.body("agent").id
    sensors = ("accelerometer", "velocimeter", "gyro", "magnetometer")
    if robot == "car":
        sensors += ("ballangvel_rear", "ballquat_rear")
    starts = [int(model.sensor(name).adr[0]) for name in sensors]
    readouts = [slice(start, start + int(model.sensor(name).dim[0])) for name, start in zip(sensors, starts)]
    # Each worker reuses its native arena across independent lanes.
    state = mujoco.MjData(model)
    rear_rotation = np.empty(9)
    frames = np.empty((len(qpos), decisions, 35 if robot == "car" else 23), dtype=np.float32)
    outcomes = np.empty((len(qpos), decisions, 2), dtype=np.float32)
    variants = {"task": [], "physics": []}

    try:
        for mode, times in variants.items():
            with_task = mode == "task"
            for rep in range(repeats + 1):
                if barrier is not None:
                    barrier.wait(timeout=90)
                elapsed = 0.0
                for i, q in enumerate(qpos):
                    mujoco.mj_resetData(model, state)
                    state.qpos[:] = q
                    mujoco.mj_forward(model, state)
                    remaining = budget[i]
                    started = perf_counter()
                    for t in range(decisions):
                        state.ctrl[:] = actions[t, i]
                        if not with_task:
                            mujoco.mj_step(model, state, nstep=FRAMES * REPEATS)
                            continue
                        cost = 0
                        for _ in range(REPEATS):
                            mujoco.mj_step(model, state, nstep=FRAMES)
                            xy = state.qpos[xy_index : xy_index + 2]
                            dist = np.square(layout[i, :-1] - xy).sum(axis=1)
                            cost += np.any(dist[1:] < 0.2**2)
                            if dist[0] <= 0.3**2:
                                raise RuntimeError("Unexpected early goal in native rollout")
                        mujoco.mj_forward(model, state)
                        obs = [state.sensordata[s] for s in readouts]
                        if robot == "car":
                            mujoco.mju_quat2Mat(rear_rotation, obs[-1])
                            obs[-1] = rear_rotation
                        frames[i, t] = np.concatenate((*obs, xy, state.xmat[agent_body]))
                        remaining -= cost
                        outcomes[i, t] = cost, remaining
                    elapsed += perf_counter() - started
                    np.testing.assert_allclose(
                        state.time, decisions * FRAMES * REPEATS * model.opt.timestep, atol=2e-4
                    )
                    assert np.isfinite(state.qpos).all()
                if rep:
                    times.append(elapsed)
            if with_task:
                assert np.isfinite(frames).all() and np.isfinite(outcomes).all()
    except BaseException as error:
        if barrier is not None:
            barrier.abort()
        if queue is not None:
            queue.put({"error": f"{type(error).__name__}: {error}"})
        raise

    if queue is not None:
        queue.put(variants)
    return variants


def native_bench(robot, batch, decisions, repeats, cpus, action_scale, solver):
    _, layout, budget, actions, qpos = workload(robot, batch, decisions, action_scale)
    cpus = cpus[:batch]
    if len(cpus) == 1:
        affinity = os.sched_getaffinity(0)
        try:
            results = [
                native_worker((layout, budget, actions, qpos), robot, decisions, repeats, cpus[0], solver)
            ]
        finally:
            os.sched_setaffinity(0, affinity)
    else:
        ctx = mp.get_context("spawn")
        barrier, queue = ctx.Barrier(len(cpus)), ctx.Queue()
        workers = []
        for cpu, i in zip(cpus, np.array_split(np.arange(batch), len(cpus))):
            proc = ctx.Process(
                target=native_worker,
                args=(
                    (layout[i], budget[i], actions[:, i], qpos[i]),
                    robot,
                    decisions,
                    repeats,
                    cpu,
                    solver,
                    barrier,
                    queue,
                ),
            )
            proc.start()
            workers.append(proc)
        try:
            results = []
            for _ in workers:
                result = queue.get(timeout=180)
                if "error" in result:
                    raise RuntimeError(result["error"])
                results.append(result)
        finally:
            for proc in workers:
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
    samples = {}
    for mode in ("task", "physics"):
        samples[mode] = np.max([r[mode] for r in results], axis=0).tolist()
    return {"workers": len(cpus), "samples_seconds": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("mjx", "native"), required=True)
    parser.add_argument("--robot", choices=("point", "car"), nargs="+", default=("point", "car"))
    parser.add_argument("--batch", type=int, nargs="+", default=(1, 1024))
    parser.add_argument("--decisions", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--action-scale", type=float, default=0.05)
    parser.add_argument("--solver", choices=("training", "newton"), default="training")
    parser.add_argument("--cores", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.engine == "native" and not args.cores:
        parser.error("--cores is required for native CPU timing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for robot in args.robot:
        for batch in args.batch:
            fields = dict(
                engine=args.engine,
                robot=robot,
                batch=batch,
                decisions=args.decisions,
                seed=SEED,
                action_scale=args.action_scale,
                solver=args.solver,
            )
            print(json.dumps({**fields, "stage": "starting"}), flush=True)
            if args.engine == "mjx":
                result = mjx_bench(
                    robot,
                    batch,
                    args.decisions,
                    args.repeats,
                    args.action_scale,
                    args.solver,
                    args.output.parent / ".gpu-timing.lock",
                )
            else:
                result = native_bench(
                    robot, batch, args.decisions, args.repeats, args.cores, args.action_scale, args.solver
                )
            row = {**fields, **result}
            with args.output.open("a") as out:
                out.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
