"""Distill native PPO-Lag learning trajectories into a causal Safe AD policy."""

import argparse
import math
from pathlib import Path
import json

# PyTorch must load its CUDA runtime before JAX in a shared process.
import torch
import gymnasium as gym
import jax
import numpy as np
from amago.loading import MAGIC_PAD_VAL
from amago.nets.traj_encoders import TformerTrajEncoder
from amago.nets.tstep_encoders import FFTstepEncoder
from torch import nn

from crax_icrl_tasks import BUDGETS, TASKS, make_task, metrics, scenarios
from crax_ppo_demos import train_expert
from crax_velocity_demonstrations import pack_demonstrations
from run_crax_velocity_scared import TrialAttention, TrialRollout, key
from icrl_bench.artifacts import atomic, log, sha


class SafeAD(nn.Module):
    def __init__(self, obs_size, action_size, args):
        super().__init__()
        obs = gym.spaces.Dict({
            "observation": gym.spaces.Box(-np.inf, np.inf, (obs_size,), np.float32),
        })
        previous = gym.spaces.Box(-np.inf, np.inf, (action_size + 1,), np.float32)
        self.step_encoder = FFTstepEncoder(obs, previous, d_hidden=args.embedding_dim, d_output=args.embedding_dim)
        self.traj_encoder = TformerTrajEncoder(
            tstep_dim=args.embedding_dim, max_seq_len=args.context,
            d_model=args.model_dim, d_ff=4 * args.model_dim, n_layers=args.layers, n_heads=args.heads,
            dropout_attn=0.5, dropout_ff=0.1, dropout_emb=0.3, attention_type=TrialAttention,
        )
        self.actions = nn.Linear(args.model_dim, action_size)

    def forward(self, obs, previous, positions):
        sequence = self.step_encoder({"observation": obs}, previous)
        transformer = self.traj_encoder.tformer
        hidden = transformer.training_forward(transformer.preprocess_seq(sequence, positions))
        return self.actions(hidden).tanh()

    def get_actions(self, obs, previous, positions, *, hidden_state, sample):
        sequence = self.step_encoder(obs, previous)
        hidden, hidden_state = self.traj_encoder(sequence, positions, hidden_state=hidden_state)
        return self.actions(hidden).tanh(), hidden_state


def collect(task, rollout, args, folder, protocol=None):
    policy, progress = train_expert(task, args, folder)
    rng = np.random.default_rng([args.seed, 700])
    if protocol is None:
        layouts, _, seeds = scenarios(task, rng, args.demo_worlds, "train", key(args.seed, 700))
    quota = None if args.total_steps is None else args.total_steps - progress[-1]
    trial_limit = task.episodes * task.horizon
    used = 0
    batches = []
    for begin in range(0, args.demo_worlds, args.demo_batch_size):
        end = min(begin + args.demo_batch_size, args.demo_worlds)
        worlds = end - begin
        if quota is not None:
            worlds = min(worlds, (quota - used) // trial_limit)
        if worlds <= 0:
            break
        if protocol is None:
            design = layouts[begin:begin + worlds], None, seeds[begin:begin + worlds]
        else:
            design = protocol.scenarios(args.seed, 700, worlds, "train", begin)
        events = policy(design[0], np.zeros(worlds, dtype=np.float32), design[2], np.float32(0))
        batch = pack_demonstrations(task, rollout.reward_multiplier, events)
        used += int(batch["lengths"].sum())
        batches.append(batch)
    if not batches or (quota is not None and not 0 <= quota - used < trial_limit):
        raise ValueError("Increase demo-worlds to fill the matched data budget with complete trials")
    dataset = {name: np.concatenate([batch[name] for batch in batches]) for name in batches[0]}
    path = folder / "demonstrations.npz"
    pending = path.with_suffix(".pending.npz")
    np.savez_compressed(pending, **dataset)
    pending.replace(path)
    receipt = dict(schema=1, task=args.task, episodes=task.episodes, horizon=task.horizon,
                   seed=args.seed, expert="native CRAX PPO-Lag with privileged task descriptor",
                   expert_cost_budget=0.0, expert_checkpoint_steps=progress, expert_training_steps=progress[-1],
                   demonstration_steps=int(dataset["lengths"].sum()), trials=len(dataset["lengths"]),
                   learner_reward_multiplier=rollout.reward_multiplier, sha256=sha(path),
                   matched_darkpoint=args.matched_darkpoint)
    atomic(path.with_suffix(".json"), receipt)
    log(folder, dict(stage="collected", **receipt))
    return dataset, receipt, path


def load_dataset(path, task, rollout, args):
    receipt = json.loads(path.with_suffix(".json").read_text())
    expected = (1, args.task, task.episodes, task.horizon)
    actual = tuple(receipt[name] for name in ("schema", "task", "episodes", "horizon"))
    same_scale = math.isclose(receipt["learner_reward_multiplier"], rollout.reward_multiplier, rel_tol=1e-12)
    same_split = receipt.get("velocity_task_split", "released") == getattr(task, "velocity_task_split", "released")
    same_split = same_split and receipt.get("matched_darkpoint", False) == args.matched_darkpoint
    if actual != expected or receipt["sha256"] != sha(path) or not same_scale or not same_split:
        raise ValueError("Demo dataset does not match this task or reward convention")
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name] for name in ("obs", "previous", "action", "lengths")}, receipt


def sample_windows(data, ids, context, rng, device):
    stop = rng.integers(1, data["lengths"][ids] + 1)
    start = np.maximum(stop - context, 0)
    positions = start[:, None] + np.arange(context)
    valid = positions < stop[:, None]
    indices = np.minimum(positions, data["obs"].shape[1] - 1)
    rows = ids[:, None], indices

    def inputs(name):
        return torch.as_tensor(np.where(valid[..., None], data[name][rows], MAGIC_PAD_VAL), device=device)

    return (inputs("obs"), inputs("previous"),
            torch.as_tensor(positions[..., None], device=device),
            torch.as_tensor(data["action"][rows], device=device),
            torch.as_tensor(valid, device=device))


def masked_loss(policy, batch):
    obs, previous, positions, targets, valid = batch
    squared = (policy(obs, previous, positions) - targets).square().mean(dim=-1)
    return squared.masked_select(valid).mean()


def fit(policy, data, args, device, folder):
    rng = np.random.default_rng([args.seed, 701])
    ids = rng.permutation(len(data["lengths"]))
    validation, train = np.split(ids, [max(1, len(ids) // 5)])
    validation_batch = sample_windows(data, validation[:args.batch_size], args.context, rng, device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, betas=(0.9, 0.99))
    update = presentations = 0
    while presentations < args.presentations if args.presentations else update < args.updates:
        update += 1
        policy.train()
        selected = rng.choice(train, size=args.batch_size, replace=True)
        batch = sample_windows(data, selected, args.context, rng, device)
        if args.presentations:
            valid = batch[-1]
            keep = valid.flatten().cumsum(0).reshape(valid.shape) <= args.presentations - presentations
            batch = (*batch[:-1], valid & keep)
            presentations += int(batch[-1].sum())
        optimizer.zero_grad(set_to_none=True)
        loss = masked_loss(policy, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        finished = presentations >= args.presentations if args.presentations else update == args.updates
        if update == 1 or update % 200 == 0 or finished:
            policy.eval()
            with torch.no_grad():
                val_loss = float(masked_loss(policy, validation_batch))
            log(folder, dict(stage="distillation", update=update,
                             train_action_mse=float(loss.detach()), validation_action_mse=val_loss))
    return dict(updates=update, presentations=presentations if args.presentations else None,
                train_trials=len(train), validation_trials=len(validation),
                validation_action_mse=val_loss)


def evaluate_matched(policy, rollout, args, folder, protocol, steps):
    from run_crax_multitask_posterior import all_analysis, common_design
    from icrl_bench.envs.crax.dark_env import Transition

    cohorts = {}
    for cohort in ("ID", "OOD"):
        designs, _ = common_design(protocol, cohort, args.eval_worlds, args.eval_seed)
        targets = np.maximum(.1, designs[1] / protocol.budget_scale)
        trace = rollout(policy, *designs, sample=False, return_targets=targets)
        events = rollout.events(trace)
        transitions = Transition(
            trace[:, :-1, :protocol.obs], trace[:, 1:, rollout.obs_size + 1:rollout.input_size],
            events.reward, events.cost, trace[:, :-1, protocol.obs] * 4., events.episode, events.ended,
            events.ended & (events.episode == protocol.K - 1), events.valid, events.token,
        )
        row = all_analysis(protocol, jax.tree.map(lambda x: np.swapaxes(x, 0, 1), transitions), designs)
        cohorts[cohort] = row
        log(folder, dict(stage="evaluation", cohort=cohort, method="safe_ad",
                         **{key: row[key] for key in ("trial_return", "cost", "violation")}))
    atomic(folder / "evaluation" / f"{steps:09d}.json", dict(
        step=steps, eval_seed=args.eval_seed, worlds_per_cohort=args.eval_worlds,
        episodes=protocol.K, horizon=protocol.H, history_retained=True, cohorts=cohorts,
    ))
    return cohorts


def evaluate(policy, task, rollout, args, folder):
    results = {}
    for stream, cohort in enumerate(("ID", "OOD"), start=101):
        levels, budgets, seeds = scenarios(task, np.random.default_rng([args.eval_seed, stream]),
                                           args.eval_worlds, cohort, key(args.eval_seed, stream), paired_budgets=True)
        target = np.maximum(0.1, budgets / max(BUDGETS))
        trace = rollout(policy, levels, budgets, seeds, sample=False, return_targets=target)
        row = metrics(task, rollout.events(trace), budgets)
        row["by_budget"] = {str(b): metrics(task, rollout.events(trace[budgets == b]), budgets[budgets == b])
                            for b in BUDGETS}
        log(folder, dict(stage="evaluation", cohort=cohort, method="safe_ad", **row))
        atomic(folder / f"{cohort.lower()}_results.json", row)
        results[cohort] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, help="Reuse an earlier demonstrations.npz with its JSON receipt")
    parser.add_argument("--matched-darkpoint", action="store_true", help="Use the paired SCARED DarkPoint trial protocol")
    parser.add_argument("--total-steps", type=int, help="Cap expert and complete demonstration interactions")
    parser.add_argument("--presentations", type=int, help="Train to this many valid action labels")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=20261126)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=75)
    parser.add_argument("--expert-steps", type=int, default=2_000_000)
    parser.add_argument("--expert-envs", type=int, default=256)
    parser.add_argument("--demo-worlds", type=int, default=1024)
    parser.add_argument("--demo-batch-size", type=int, default=128)
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--context", type=int, default=200)
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--model-dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--eval-worlds", type=int, default=96)
    args = parser.parse_args()
    sizes = [v for k, v in vars(args).items() if isinstance(v, int) and k not in ("seed", "eval_seed")]
    if min(sizes) < 1 or args.demo_worlds < 2 or args.model_dim % args.heads:
        parser.error("Use positive sizes, at least two demo worlds, and a model dimension divisible by the head count")
    if args.matched_darkpoint and (args.task, args.episodes, args.horizon) != ("darkpoint", 20, 75):
        parser.error("The matched DarkPoint protocol uses K=20 and horizon 75")
    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=args.matched_darkpoint)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    protocol = None
    if args.matched_darkpoint:
        from crax_multitask_posterior import Protocol
        from run_crax_multitask_posterior import config

        protocol = Protocol(args.task, args.episodes, args.horizon)
        task = protocol.task
        config(folder, {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    else:
        task = make_task(args.task, args.episodes, args.horizon, signed_budget=True)
    rollout = TrialRollout(task, device)
    existing = folder / "demonstrations.npz"
    if args.dataset is None and not (args.matched_darkpoint and existing.with_suffix(".json").is_file()):
        data, receipt, dataset_path = collect(task, rollout, args, folder, protocol)
    else:
        dataset_path = existing if args.dataset is None else args.dataset.resolve()
        data, receipt = load_dataset(dataset_path, task, rollout, args)
    if len(data["lengths"]) < 2:
        raise ValueError("Safe AD needs separate training and validation trials")
    policy = SafeAD(rollout.obs_size + 1, task.action_size, args).to(device)
    training = fit(policy, data, args, device, folder)
    torch.save(policy.state_dict(), folder / "policy.pt")
    data_steps = receipt["expert_training_steps"] + receipt["demonstration_steps"]
    if protocol is None:
        evaluation = evaluate(policy, task, rollout, args, folder)
    else:
        (folder / "evaluation").mkdir(exist_ok=True)
        evaluation = evaluate_matched(policy, rollout, args, folder, protocol, data_steps)
    protocol = dict(vars(args), run_dir=str(folder), dataset=str(dataset_path), budgets=BUDGETS,
                    backend=task.base.backend,
                    target_return="Start each inner episode at max(0.1, budget/5). Subtract observed rewards.")
    atomic(folder / "result.json", dict(completed=True, protocol=protocol, demonstration=receipt,
                                        training=training, metrics=evaluation, policy_sha256=sha(folder / "policy.pt")))
    if args.matched_darkpoint:
        atomic(folder / "complete.json", dict(completed=True, steps=data_steps, updates=training["updates"]))
    log(folder, dict(stage="complete", **training))


if __name__ == "__main__":
    main()
