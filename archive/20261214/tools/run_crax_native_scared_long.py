"""Native Point implicit-history SCARED, with complete-trial replay checkpoints.

Use the released JAX learner and paper-sized Transformer. The long convergence
study matches minibatch size and fresh-data update density to the explicit arms.
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes, to_bytes

from crax_native_point import NativeDarkPoint, configure_paper_model
import run_crax_belief_ppo as protocol
from run_crax_joint_scared import Replay, checkpoint, pack_tokens, save_replay
from icrl_bench.learners.scared import learner
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, log, sha


INPUT_SIZE = 27  # remaining budget, 23 public observations, previous reward/action


class NativeImplicitCollector:
    def __init__(self, episodes, horizon):
        self.task = NativeDarkPoint(episodes, horizon)
        self.rollout = self.task.make_collector(1, scared=True)

    def close(self):
        self.task.close()

    def collect(self, model, layouts, budgets, seeds, key, *, privileged=False):
        if privileged:
            raise ValueError("The native implicit SCARED policy is public-history only")
        trial = self.rollout(model, layouts, budgets, seeds, key, np.int32(self.task.episodes))
        return SimpleNamespace(trial=trial, initial_budget=np.asarray(budgets, np.float32))


def implicit_batch(token, valid, budgets, episodes):
    """Exactly reproduce the collector's [budget, obs, prev reward, prev a] frames."""
    packed = pack_tokens(token, valid, budgets, episodes)
    token, valid = np.asarray(token, np.float32), np.asarray(valid, bool)
    budgets = np.asarray(budgets, np.float32)
    # At a soft reset the actual wrapper returns the terminal observation and
    # a replenished budget. Preserve that observation rather than inventing
    # a different post-reset state. All nonterminal next frames are recorded.
    next_budget = np.where(packed.reset, budgets[:, None], token[..., 23] - packed.cost)
    np.testing.assert_allclose(next_budget[:, :-1][valid[:, 1:]],
                               token[:, 1:, 23][valid[:, 1:]], atol=2e-4, rtol=1e-6)
    next_budget[:, :-1] = np.where(valid[:, 1:], token[:, 1:, 23], next_budget[:, :-1])
    initial = np.concatenate((budgets[:, None], token[:, 0, :23],
                              np.zeros((len(budgets), 3), np.float32)), axis=-1)
    following = np.concatenate((next_budget[..., None], token[..., 28:51],
                                packed.reward[..., None], packed.action), axis=-1)
    following = np.where(valid[..., None], following, np.float32(net.PAD))
    features = np.concatenate((initial[:, None], following), axis=1).astype(np.float32)
    return learner.Batch(features, packed.reward, packed.cost, packed.reset, packed.terminal, valid, budgets)


def load_batch(path, episodes):
    with np.load(path, allow_pickle=False) as data:
        return implicit_batch(data["token"], data["valid"], data["budgets"], episodes)


def deploy(state):
    return dict(params=state["params"], spectral=state["spectral"], input_norm=state["input_norm"])


def make_update(settings, batch_size, microbatch, block):
    @jax.jit
    def update(state, storage, size, rng):
        def step(state, key):
            sample_key, learner_key = jax.random.split(key)
            indices = jax.random.randint(sample_key, (batch_size,), 0, size)
            batch = jax.tree.map(lambda x: x[indices], storage)
            state, info = learner.learner_step(state, batch, learner_key, settings, microbatch)
            info = dict(info, policy_learning_rate=info["learning_rate"])
            return state, info
        return jax.lax.scan(step, state, jax.random.split(rng, block))
    return update


def fit(args, collector):
    folder = args.run_dir
    settings = learner.Settings(action_size=2, episodes=args.episodes, reward_multiplier=10., cost_multiplier=.1,
                                unused_budget_fraction=1., paper_optimizer=True,
                                skip_inactive_cost_scorer=True, save_critic_matmuls=True,
                                attention=getattr(args,"attention","xla"))
    planned = math.ceil(getattr(args,"total_updates",args.steps*args.updates_per_100k/100000)/args.block_updates)*args.block_updates
    protocol.save_config(folder, args, dict(method="native_implicit_scared", settings=settings.__dict__,
                         gammas=list(net.GAMMAS), reward_critics=net.CRITICS, cost_critics=net.CRITICS,
                         planned_rl_updates=planned, replay_complete_trials=True, actor_dropout=net.DROPOUT,
                         privileged_actor=False, privileged_critics=False, teacher_interventions=False,
                         observation_layout="remaining_budget,public_observation,previous_reward,previous_action",
                         inherited_bc_updates=0))
    if (folder / "fit.json").exists():
        protocol.verified_model(folder)
        return
    start = perf_counter()
    state = learner.initial_state(protocol.key(args.seed, 771), INPUT_SIZE, 2)
    replay = Replay(args.replay_trials)
    update = make_update(settings, args.batch_size, args.microbatch, args.block_updates)
    progress = dict(rounds=[], new_student_steps=0, learner_updates=0, sampled_transitions=0,
                    collect_seconds=0., learning_seconds=0., session_seconds=0.)
    status = folder / "training.json"
    if status.exists():
        progress = json.loads(status.read_text())
        saved = folder / progress["checkpoint"]
        if sha(saved) != progress["checkpoint_sha256"]:
            raise RuntimeError("Corrupt implicit learner checkpoint")
        state = jax.device_put(from_bytes(state, saved.read_bytes()))
        for row in progress["rounds"]:
            path = folder / row["replay"]
            if sha(path) != row["replay_sha256"]:
                raise RuntimeError("Changed implicit training replay")
            replay.add(load_batch(path, args.episodes))
    else:
        checkpoint(folder, state, progress)
    inherited_seconds = progress["session_seconds"]
    while True:
        wanted = min(planned, int(progress["new_student_steps"] / args.steps * planned))
        wanted = wanted // args.block_updates * args.block_updates
        if progress["new_student_steps"] >= args.steps:
            wanted = planned
        while progress["learner_updates"] < wanted:
            index = progress["learner_updates"]
            begin = perf_counter()
            state, info = update(state, replay.storage, np.int32(replay.size), protocol.key(args.seed, 775, index))
            info = jax.device_get(info)
            elapsed = perf_counter() - begin
            if not all(np.isfinite(v).all() for v in info.values()):
                raise RuntimeError(f"Nonfinite implicit update {index}")
            progress["learner_updates"] += args.block_updates
            progress["sampled_transitions"] += int(info["valid_transitions"].sum())
            progress["learning_seconds"] += elapsed
            progress["session_seconds"] = inherited_seconds + perf_counter() - start
            if (index == 0 or progress["learner_updates"] == wanted or
                    progress["learner_updates"] // args.log_every != index // args.log_every):
                log(folder, dict(stage="learning", round=len(progress["rounds"]), steps=progress["new_student_steps"],
                                 updates=progress["learner_updates"], target_updates=planned, replay_trials=replay.size,
                                 update_seconds=elapsed / args.block_updates,
                                 total_sampled_transitions=progress["sampled_transitions"],
                                 **{k: float(np.mean(v)) for k, v in info.items()}))
            if (progress["learner_updates"] == wanted or
                    progress["learner_updates"] // args.checkpoint_every != index // args.checkpoint_every):
                checkpoint(folder, state, progress)
        if progress["new_student_steps"] >= args.steps:
            break
        index = len(progress["rounds"])
        begin = perf_counter()
        worlds = args.num_envs
        if progress["rounds"]:
            last = progress["rounds"][-1]
            average = last["active_steps"] / last["worlds"]
            remaining = args.steps - progress["new_student_steps"]
            if remaining < last["active_steps"]:
                worlds = max(1, min(worlds, math.ceil(remaining / average)))
        rng = np.random.default_rng([args.seed, 17800 + index])
        layouts, budgets, seeds = collector.task.native_scenarios(rng, worlds, "train")
        roll = collector.collect(deploy(state), layouts, budgets, seeds, protocol.key(args.seed, 781, index))
        token, valid = roll.trial.token, roll.trial.student.valid
        batch = implicit_batch(token, valid, budgets, args.episodes)
        np.testing.assert_array_equal(token[..., 24:26], roll.trial.student.action)
        path = folder / f"replay-{index + 1:03d}.npz"
        save_replay(path, token, valid, budgets, seeds)
        replay.add(batch)
        measured = protocol.episode_metrics(roll, args.episodes)
        elapsed = perf_counter() - begin
        row = dict(round=index + 1, replay=path.name, replay_sha256=sha(path),
                   collected_with_updates=progress["learner_updates"], collect_seconds=elapsed, **measured)
        progress["rounds"].append(row)
        progress["new_student_steps"] += int(valid.sum())
        progress["collect_seconds"] += elapsed
        progress["session_seconds"] = inherited_seconds + perf_counter() - start
        log(folder, dict(stage="collected", steps=progress["new_student_steps"], updates=progress["learner_updates"],
                         **row))
        checkpoint(folder, state, progress)
    counts = protocol.counts_sum([])
    counts["student_steps"] = progress["new_student_steps"]
    progress.update(counts, lambda_final=float(state["lagrange"]), replay_worlds=replay.count,
                    replay_buffer_worlds=replay.size,
                    sample_reuse=progress["sampled_transitions"] / progress["new_student_steps"])
    checkpoint(folder, state, progress)
    protocol.finish(folder, deploy(state), progress, start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("train", "eval"), default="train")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=1000000)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--horizon", type=int, default=75)
    p.add_argument("--num-envs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--attention",choices=("xla","cudnn"),default=argparse.SUPPRESS)
    p.add_argument("--total-updates",type=int,default=argparse.SUPPRESS,help="Explicit learner-update budget, independent of interaction budget")
    p.add_argument("--updates-per-100k", type=int, default=3333)
    p.add_argument("--block-updates", type=int, default=8)
    p.add_argument("--replay-trials", type=int, default=4096)
    p.add_argument("--log-every", type=int, default=256)
    p.add_argument("--checkpoint-every", type=int, default=512)
    p.add_argument("--evaluate-after", action="store_true")
    p.add_argument("--eval-worlds", type=int, default=100)
    p.add_argument("--eval-batch", type=int, default=20)
    p.add_argument("--eval-cohorts", nargs="+", choices=("ID", "OOD"), default=("ID", "OOD"))
    p.add_argument("--eval-seed", type=int)
    p.add_argument("--evaluation-output", type=Path)
    args = p.parse_args()
    args.ablate_belief = False
    if (min(args.steps, args.episodes, args.horizon, args.num_envs, args.batch_size, args.microbatch,
            args.updates_per_100k, args.block_updates, args.replay_trials, args.log_every, args.checkpoint_every) < 1
            or args.batch_size % args.microbatch or getattr(args,"total_updates",1)<1):
        p.error("Invalid complete-trial replay settings")
    jax.config.update("jax_default_matmul_precision", "high")
    configure_paper_model()
    collector = NativeImplicitCollector(args.episodes, args.horizon)
    try:
        if args.mode == "train":
            fit(args, collector)
        if args.mode == "eval" or args.evaluate_after:
            protocol.evaluate(args, collector)
    finally:
        collector.close()


if __name__ == "__main__":
    main()
