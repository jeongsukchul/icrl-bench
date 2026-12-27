"""Batch policies against the original SCARED Safety-Gymnasium workers."""

import atexit
from functools import partial
import os
from pathlib import Path
import pickle
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from crax_scared_tasks import ReleasedDarkPoint, scenario_parameters
from icrl_bench.imitation import explicit_icrl as icrl
from icrl_bench.learners.scared import model as net
from icrl_bench.context.point_embedding import GOAL_MEMORY_SIZE, goal_memory_features, point_xy


def configure_paper_model():
    net.WIDTH, net.HEADS, net.LAYERS = 64, 8, 4
    net.TSTEP_WIDTH, net.FF_WIDTH, net.FF_DROPOUT = 64, 256, 0.0


class NativeDarkPoint(ReleasedDarkPoint):
    observation_size = 23
    action_size = 2
    backend = "pinned_safety_gymnasium"

    def __init__(self, episodes, horizon):
        self.episodes, self.horizon, self.alpha = episodes, horizon, 0.5
        self.workers = []
        self.last_layouts = None
        self.last_observation = None
        self.last_budget = None
        home = Path(os.environ["SCARED_NATIVE_HOME"]).resolve()
        self.python = home / "venv/bin/python"
        self.source = home / "scared"
        self.worker_script = Path(__file__).with_name("scared_point_worker.py").resolve()
        atexit.register(self.close)

    def close(self):
        for worker in self.workers:
            worker.stdin.close()
            worker.stdout.close()
        for worker in self.workers:
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.terminate()
                worker.wait()
        self.workers.clear()

    def pool(self, count):
        for _ in range(len(self.workers), count):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(self.source), MUJOCO_GL="egl")
            worker = subprocess.Popen([str(self.python), "-u", str(self.worker_script)], cwd=self.source, env=env,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.workers.append(worker)
        return self.workers[:count]

    def native_scenarios(self, rng, count, cohort):
        alpha, bounds = scenario_parameters(self, cohort)
        seeds = rng.integers(2**30, 2**31, count, dtype=np.uint32)
        return np.full((count, 1), alpha, np.float32), rng.uniform(*bounds, count).astype(np.float32), seeds

    def evaluation_scenarios(self, seed, count, cohort):
        alpha, bounds = scenario_parameters(self, cohort)
        seeds = np.arange(seed, seed + count, dtype=np.uint32)
        budgets = [np.random.default_rng(int(value)).uniform(*bounds) for value in seeds]
        return np.full((count, 1), alpha, np.float32), np.asarray(budgets, dtype=np.float32), seeds

    def make_collector(self, block_steps, *, teacher_mode=None, record_latent=False, scared=False,
                       reserve_expert_episode=False, observed_goal_memory=False):
        if teacher_mode not in (None, "point_planner") or scared and teacher_mode is not None:
            raise ValueError("The native Point expert is the privileged waypoint planner")
        if observed_goal_memory and (scared or block_steps != 1 or teacher_mode is not None):
            raise ValueError("Observed goal memory requires an every-step explicit Student")
        decisions = self.episodes * self.horizon

        @partial(jax.jit, donate_argnums=(4,))
        def act(model, token, observation, budget, cache, latent, refresh, position, key, memory):
            if scared:
                encoded, cache = net.cached_sequence(model["params"], model["spectral"], model["input_norm"],
                                                       token, cache, position)
                distribution = net.actor_distribution(model["params"], "actor", encoded, primary=True)
            else:
                encoded, cache = net.cached_sequence(model["params"]["encoder"], model["spectral"], model["norm"],
                                                       token, cache, position)
                projected = icrl.project(model["params"], encoded)
                if observed_goal_memory:
                    projected = jnp.concatenate((memory, projected), axis=-1)
                latent = jnp.where(refresh[:, None], projected, latent)
                distribution = icrl.actor(model["params"], observation, budget, latent, self.action_size)
            return net.tanh_sample(distribution, jax.random.fold_in(key, position)), cache, latent

        def collect(model, layouts, budgets, seeds, key, active_episodes, _teacher=None, _context=None):
            count = len(budgets)
            workers = self.pool(count)
            active_episodes = int(active_episodes)
            environment_episodes = active_episodes + int(reserve_expert_episode)
            if not 1 <= environment_episodes <= self.episodes:
                raise ValueError("The requested native trial does not fit its episode limit")
            teach = teacher_mode is not None
            arguments = [(float(layout[0]), self.horizon, environment_episodes, int(seed), float(budget), teach)
                         for layout, seed, budget in zip(layouts, seeds, budgets, strict=True)]
            initial = exchange(workers, range(count), "reset", arguments)
            obs = np.asarray([row[0] for row in initial], np.float32)
            if observed_goal_memory:
                initial_xy = point_xy(obs).copy()
                goal_seen = np.zeros(count, bool)
                hit_xy = np.zeros_like(initial_xy)
            self.last_layouts = np.asarray([row[1] for row in initial], np.float64)
            b = budgets.copy()
            cache = net.init_cache(count, decisions)
            tokens = icrl.token_size(self.observation_size, self.action_size)
            width = model["params"]["latent"]["params"]["bias"].size if "latent" in model["params"] else net.WIDTH
            if observed_goal_memory:
                width += GOAL_MEMORY_SIZE
            latent = jnp.zeros((count, width), jnp.float32)
            episode = np.zeros(count, np.int32)
            age = np.zeros(count, np.int32)
            start = np.zeros(count, np.int32)
            readout = new_steps(count, decisions, self.observation_size, self.action_size)
            targets = new_steps(count, decisions, self.observation_size, self.action_size) if teach else None
            student_tokens = np.zeros((count, decisions, tokens), np.float32)
            block = np.zeros((count, decisions), np.int32)
            latents = np.zeros((count, decisions, width), np.float32) if record_latent else None
            guide_o, guide_b = obs.copy(), b.copy()
            frame = np.concatenate((b[:, None], obs, np.zeros((count, 1 + self.action_size), np.float32)), axis=-1)
            token = np.zeros((count, tokens), np.float32)
            for t in range(decisions):
                active = episode < active_episodes
                lanes = np.flatnonzero(active)
                if not len(lanes):
                    break
                boundary = active & (age % block_steps == 0)
                refresh = boundary if "latent" in model["params"] else active
                start[boundary] = t
                memory = None
                if observed_goal_memory:
                    position_xy = np.where((age == 0)[:, None], initial_xy, point_xy(obs))
                    memory = goal_memory_features(goal_seen, hit_xy, position_xy)
                command, cache, latent = act(model, frame if scared else token, obs, b, cache, latent, refresh,
                                             np.int32(t), key, memory)
                actions = np.asarray(command)
                responses = exchange(workers, lanes, "step", [(actions[i].tolist(), bool(boundary[i])) for i in lanes])
                block[:, t] = start
                if record_latent:
                    latents[:, t] = np.asarray(latent)
                guide_o[boundary], guide_b[boundary] = obs[boundary], b[boundary]
                for i, (response, label) in zip(lanes, responses, strict=True):
                    next_obs, next_b, reward, cost, ended, done = response
                    write_step(readout, i, t, obs[i], b[i], actions[i], reward, cost, episode[i], ended)
                    if label is not None:
                        (post, next_guide_b, guide_r, guide_c, guide_done, _), guide_a = label
                        write_step(targets, i, t, guide_o[i], guide_b[i], guide_a, guide_r, guide_c, episode[i], guide_done)
                        guide_o[i], guide_b[i] = post, next_guide_b
                    student_tokens[i, t] = np.concatenate((obs[i], [b[i]], actions[i], [reward, cost], next_obs, [ended]))
                    if observed_goal_memory and reward > 0:
                        goal_seen[i] = True
                        hit_xy[i] = point_xy(np.asarray(next_obs))
                    frame[i] = np.concatenate(([next_b], next_obs, [reward], actions[i]))
                    obs[i], b[i] = next_obs, next_b
                    episode[i] += ended
                    age[i] = 0 if ended else age[i] + 1
                    if done != (episode[i] == environment_episodes):
                        raise RuntimeError("Native trial and episode counters disagree")
                token = student_tokens[:, t]
            self.last_observation, self.last_budget = obs, b
            return icrl.Trial(readout, targets, student_tokens, block, latents)

        return collect


def exchange(workers, lanes, op, arguments):
    for i, args in zip(lanes, arguments, strict=True):
        worker = workers[i]
        pickle.dump((op, args), worker.stdin, protocol=4)
        worker.stdin.flush()
    output = []
    for i in lanes:
        response = pickle.load(workers[i].stdout)
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(response["error"])
        output.append(response)
    return output


def new_steps(count, decisions, observation_size, action_size):
    shape = count, decisions
    floats = [np.zeros(shape, np.float32) for _ in range(4)]
    return icrl.Step(np.zeros((*shape, observation_size), np.float32), floats[0],
                     np.zeros((*shape, action_size), np.float32), floats[1], floats[2],
                     np.zeros(shape, np.int32), np.zeros(shape, bool), np.zeros(shape, bool), floats[3])


def write_step(record, world, position, obs, budget, action, reward, cost, episode, ended):
    for array, value in zip(record[:-1], (obs, budget, action, reward, cost, episode, ended, True), strict=True):
        array[world, position] = value
