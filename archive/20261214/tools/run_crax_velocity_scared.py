"""Run the released SCARED learner on CRAX SafeVelocity or DarkPoint."""

import argparse
import importlib.metadata
import json
from functools import partial
from pathlib import Path
import random
import subprocess
from time import monotonic
from types import SimpleNamespace

# Load the PyTorch CUDA runtime before JAX in a shared CUDA process.
import torch
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from amago import agent as scared
from amago import loading, utils
from amago.nets import traj_encoders, tstep_encoders
from amago.nets.transformer import SelfAttention
from torch.nn import functional as F

import crax_scared_release as release
import crax_scared_replay as replay_storage
from crax_icrl_tasks import BUDGETS, TASKS, feedback, history_inputs, make_task, metrics, scenarios
from run_crax_velocity import key
from icrl_bench.artifacts import atomic, log, sha
from icrl_bench.envs.crax.dark_env import State
from icrl_bench.envs.crax.velocity_trial import ID_LIMITS, OOD_RANGE, TRAIN_RANGES, VelocityTrial


SCARED_COMMIT = "4d6ac5bdff7e97d55274e8727e4b13b29acebcfa"
LEARNING_RATE = 3e-4
WARMUP_UPDATES = 500
LAMBDA_RATE = 3e-5


class TrialAttention(SelfAttention):
    """Portable causal attention with one cache position shared by synchronous lanes."""

    def forward(self, qkv, key_cache=None, val_cache=None, cache_seqlens=None):
        queries, keys, values = qkv.unbind(dim=2)
        if key_cache is not None:
            capacity = key_cache.shape[1]
            position = cache_seqlens % capacity
            key_cache[:, position:position + 1].copy_(keys)
            val_cache[:, position:position + 1].copy_(values)
            length = min(cache_seqlens + 1, capacity)
            keys, values = key_cache[:, :length], val_cache[:, :length]
        attended = F.scaled_dot_product_attention(
            queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2),
            is_causal=self.causal and key_cache is None,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return attended.transpose(1, 2)


class TrialCache:
    def __init__(self, reference_cache):
        self.keys = reference_cache.key_cache.data
        self.values = reference_cache.val_cache.data
        self.position = 0

    def __getitem__(self, layer):
        return self.keys[layer], self.values[layer], self.position

    def update(self):
        self.position += 1


def observation_width(env, *, released=False):
    if released:
        return (env.base.observation_size if isinstance(env, VelocityTrial) else env.observation_size) + 1
    return env.observation_size + 3 + (1 if hasattr(env, "base_limit") else env.observation_size)


def build_agent(env, device, *, paper=False, released=False, no_transformer=False):
    obs = gym.spaces.Dict({
        "observation": gym.spaces.Box(-np.inf, np.inf, (observation_width(env, released=released),), np.float32),
    })
    rl2 = gym.spaces.Box(-np.inf, np.inf, (env.action_size + 1,), np.float32)
    actions = gym.spaces.Box(-1.0, 1.0, (env.action_size,), np.float32)
    point = isinstance(env, release.ReleasedDarkPoint)
    if released:
        tstep = tstep_encoders.FFTstepEncoder
        if no_transformer:
            encoder = partial(traj_encoders.FFTrajEncoder, d_model=256, d_ff=1024, n_layers=3, dropout=0.05)
        else:
            encoder = partial(traj_encoders.TformerTrajEncoder, attention_type=TrialAttention)
        memory = {"critic_type": release.CheckpointedCritics}
    else:
        tstep = partial(tstep_encoders.FFTstepEncoder, d_hidden=64, d_output=64)
        encoder = partial(traj_encoders.TformerTrajEncoder, d_model=64, n_layers=4, d_ff=256, n_heads=8,
                          attention_type=TrialAttention, dropout_ff=0.0 if paper else 0.05)
        memory = {}
    return scared.Agent(
        obs_space=obs, rl2_space=rl2, action_space=actions, max_seq_len=env.episodes * env.horizon + 1,
        tstep_encoder_type=tstep, traj_encoder_type=encoder,
        reward_multiplier=10.0 if point else 1.0, cost_multiplier=0.1 if point else 1.0,
        constrained_config=SimpleNamespace(fixed_lagrangian_multiplier=None, lambda_init=0.0,
                                           lambda_lr=LAMBDA_RATE, lambda_upper_bound=None,
                                           max_unused_fraction=1.0 if point else 10.0),
        **memory,
    ).to(device)


class TrialRollout:
    def __init__(self, env, device, *, legacy_observation_padding=False, released=False):
        self.env, self.device = env, device
        self.legacy_observation_padding = legacy_observation_padding
        self.steps = env.episodes * env.horizon
        self.obs_size = observation_width(env, released=released)
        self.rl2_size = env.action_size + 1
        self.input_size = self.obs_size + self.rl2_size
        reward_scale = 5.0 / (env.horizon * 2.0 * env.base_limit) if hasattr(env, "base_limit") else 1.0
        self.reward_multiplier = reward_scale / env.reward_scale
        observe = jax.vmap(env.observe)
        raw_velocity = released and isinstance(env, VelocityTrial)

        @jax.jit
        def reset(limits, budgets, seeds):
            start_keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(seeds, 19)
            home = jax.vmap(env.initial_physics)(limits, start_keys)
            zero = jnp.zeros(len(budgets), dtype=jnp.int32)
            state = State(home, zero, zero, budgets)
            seen = home.obs if raw_velocity else observe(home, zero)
            first = (jnp.concatenate((budgets[:, None], seen), axis=1) if released
                     else jnp.concatenate((seen, budgets[:, None] / 4.0), axis=1))
            inputs = jnp.pad(first, ((0, 0), (0, self.input_size + 7 - first.shape[1])))
            return state, home, inputs

        @jax.jit
        def advance(state, home, limits, budgets, action):
            following, event = jax.vmap(env.step)(state, home, limits, budgets, action)
            next_observation = (following.physics.obs if raw_velocity
                                else observe(following.physics, following.step))
            signals = feedback(env, event.token)
            previous_speed = signals[:, 0] if isinstance(env, VelocityTrial) else jnp.zeros_like(event.reward)
            observation = (jnp.concatenate((following.budget[:, None], next_observation), axis=1) if released
                           else history_inputs(jnp, next_observation, following.budget, event.cost,
                                               event.ended, signals))
            rl2 = jnp.concatenate((event.reward[:, None] * self.reward_multiplier, action), axis=1)
            outcome = jnp.stack((event.reward, event.cost, event.episode, event.ended,
                                 event.trial_done & event.valid, event.valid, previous_speed), axis=1)
            return following, jnp.concatenate((observation, rl2, outcome), axis=1)

        self.reset = reset
        self.advance = advance

    @torch.no_grad()
    def __call__(self, policy, limits, budgets, seeds, *, sample, return_targets=None):
        policy.eval()
        n = len(limits)
        if return_targets is not None:
            initial_return = torch.as_tensor(return_targets, dtype=torch.float32, device=self.device)
            remaining_return = initial_return
        limits, budgets, seeds = map(jax.device_put, (limits, budgets, seeds))
        state, home, initial = self.reset(limits, budgets, seeds)
        trace = torch.empty((n, self.steps + 1, self.input_size + 7), dtype=torch.float32, device=self.device)
        trace[:, 0].copy_(torch.from_dlpack(initial))
        positions = torch.arange(self.steps, device=self.device, dtype=torch.long)[None, :, None]
        initial_hidden = policy.traj_encoder.init_hidden_state(n, self.device)
        cache = TrialCache(initial_hidden) if initial_hidden is not None else None
        for t in range(self.steps):
            frame = trace[:, t:t + 1]
            observation = frame[..., :self.obs_size]
            if return_targets is not None:
                observation = torch.cat((observation, remaining_return[:, None, None]), dim=-1)
            action, cache = policy.get_actions(
                {"observation": observation},
                frame[..., self.obs_size:self.input_size],
                positions[:, t:t + 1].expand(n, -1, -1),
                hidden_state=cache, sample=sample,
            )
            action_jax = jax.dlpack.from_dlpack(action[:, 0].contiguous())
            state, inputs = self.advance(state, home, limits, budgets, action_jax)
            trace[:, t + 1].copy_(torch.from_dlpack(inputs))
            if return_targets is not None:
                outcome = trace[:, t + 1, -7:]
                remaining_return = torch.where(outcome[:, 3].bool(), initial_return,
                                               remaining_return - self.reward_multiplier * outcome[:, 0])
            if (t + 1) % 32 == 0 and bool((trace[:, 1:t + 2, -3].sum(dim=1) == 1).all()):
                break
        trace = trace[:, :t + 2].cpu().numpy()
        events = self.events(trace)
        if not (np.all(events.ended.sum(axis=1) == self.env.episodes)
                and np.isfinite(trace).all()):
            raise RuntimeError("SCARED received non-finite data or incomplete trials")
        return trace

    @staticmethod
    def events(trace):
        reward, cost, episode, ended, _, valid, speed = np.moveaxis(trace[:, 1:, -7:], -1, 0)
        return SimpleNamespace(reward=reward, cost=cost, episode=episode.astype(np.int32),
                               ended=ended.astype(bool), valid=valid.astype(bool),
                               token=np.stack((speed, np.zeros_like(speed)), axis=-1))

    def batch(self, traces, budgets):
        max_frames = max(len(row) for row in traces)
        padded = np.zeros((len(traces), max_frames, self.input_size + 7), dtype=np.float32)
        # The encoder excludes padding from InputNorm only when all input features are the sentinel.
        padding_start = self.obs_size if self.legacy_observation_padding else 0
        padded[..., padding_start:self.input_size] = loading.MAGIC_PAD_VAL
        for i, trace in enumerate(traces):
            padded[i, :len(trace)] = trace
        batch = torch.from_numpy(padded).to(self.device)
        outcomes = batch[:, 1:, -7:]
        return loading.Batch(
            obs={"observation": batch[..., :self.obs_size]},
            rl2s=batch[..., self.obs_size:self.input_size],
            rews=outcomes[..., :1] * self.reward_multiplier,
            dones=outcomes[..., 4:5].bool(),
            actions=batch[:, 1:, self.obs_size + 1:self.input_size].clamp(-1, 1),
            time_idxs=torch.arange(max_frames, device=self.device)[None, :, None].expand(len(batch), -1, -1),
            infos={
                "cost": outcomes[..., 1],
                "soft_reset": outcomes[..., 3],
                "cost_limit": torch.as_tensor(budgets, device=self.device)[:, None].expand_as(outcomes[..., 1]),
            },
        )


def train(policy, rollout, args, folder):
    released = getattr(args, "profile", "local") == "released"
    rng = np.random.default_rng(args.seed)
    extra_replay_rng = np.random.default_rng([args.seed, 1])
    learner_rng = np.random.default_rng([args.seed, 2]) if released else rng
    sample_scenarios = release.scenarios if released else scenarios
    replay = [None] * args.replay_trajectories
    incremental_replay = getattr(args, "incremental_replay", False)
    replay_chunks = []
    trajectories, steps, updates, rounds = 0, 0, 0, 0
    positive_cost_steps, cost_critic_updates = 0, 0
    requested_updates = args.updates_per_round + args.extra_updates_per_round
    nominal_steps = args.train_worlds * rollout.steps
    critic_heads = {"actor": policy.actor, "reward_critic": policy.critics, "cost_critic": policy.cost_critics}
    if getattr(args, "profile", "local") == "paper":
        optimizer = torch.optim.Adam(policy.trainable_params, lr=LEARNING_RATE, betas=(0.9, 0.99))
    else:
        optimizer = torch.optim.AdamW(policy.trainable_params, lr=LEARNING_RATE, weight_decay=1e-3)
    schedule = utils.get_constant_schedule_with_warmup(optimizer, num_warmup_steps=WARMUP_UPDATES)
    if getattr(args, "resume", False):
        record = torch.load(folder / "learner.pt", map_location="cpu", weights_only=True)
        policy.load_state_dict(record["policy"])
        optimizer.load_state_dict(record["optimizer"])
        schedule.load_state_dict(record["schedule"])
        policy.lagrange.lagrangian_multiplier.data.copy_(record["lambda"])
        policy.lagrange.lambda_optimizer.load_state_dict(record["lambda_optimizer"])
        rng.bit_generator.state = record["environment_rng"]
        learner_rng.bit_generator.state = record["learner_rng"]
        torch.set_rng_state(record["torch_rng"])
        torch.cuda.set_rng_state(record["cuda_rng"], rollout.device)
        trajectories, steps, updates, rounds, positive_cost_steps, cost_critic_updates = record["progress"]
        replay_chunks = replay_storage.restore(folder, record, replay, incremental_replay)
        log(folder, dict(stage="resumed", round=rounds, steps=steps, updates=updates))
    while steps < args.steps:
        started = monotonic()
        limits, budgets, seeds = sample_scenarios(
            rollout.env, rng, args.train_worlds, "train", key(args.seed, 1000 + rounds))
        trace = rollout(policy, limits, budgets, seeds, sample=True)
        events = rollout.events(trace)
        lengths = events.valid.sum(axis=1)
        positive_cost_steps += int(np.count_nonzero(events.valid & (events.cost > 0)))
        first_new = trajectories
        for frames, length, budget in zip(trace, lengths, budgets, strict=True):
            replay[trajectories % len(replay)] = (frames[:length + 1].copy(), budget)
            trajectories += 1
        steps += int(lengths.sum())
        collection_seconds = monotonic() - started
        updates_per_round = (release.target_updates(steps, nominal_steps, requested_updates) - updates
                             if released else requested_updates)
        if released:
            log(folder, dict(stage="collected", round=rounds + 1, steps=steps, updates=updates,
                             pending_updates=updates_per_round, positive_cost_steps=positive_cost_steps,
                             collection_seconds=collection_seconds))
        started = monotonic()
        cost_weight = args.cost_critic_weight
        if args.cost_critic_wait_for_cost and positive_cost_steps == 0:
            cost_weight = 0.0
        if hasattr(policy, "cost_critic_weight"):
            policy.cost_critic_weight = cost_weight
        policy.train()
        for update in range(updates_per_round):
            replay_rng = learner_rng if released or update < args.updates_per_round else extra_replay_rng
            ids = replay_rng.integers(min(trajectories, len(replay)), size=args.batch_size)
            traces, batch_budgets = zip(*(replay[i] for i in ids), strict=True)
            batch = rollout.batch(traces, np.asarray(batch_budgets, dtype=np.float32))
            optimizer.zero_grad(set_to_none=True)
            critic, actor = policy(batch, log_step=False)
            valid = ~(batch.rl2s[:, 1:] == loading.MAGIC_PAD_VAL).all(dim=-1, keepdim=True)
            critic_loss = utils.masked_avg(critic, valid[:, :, None, :, None].expand_as(critic))
            actor_loss = utils.masked_avg(actor, valid.unsqueeze(-1).expand_as(actor))
            (actor_loss + 10.0 * critic_loss).backward()
            if update + 1 == updates_per_round:
                head_norms = {
                    f"{name}_grad_norm": float(torch.nn.utils.get_total_norm(
                        p.grad for p in module.parameters() if p.grad is not None
                    ))
                    for name, module in critic_heads.items()
                }
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
            policy.soft_sync_targets()
            optimizer.step()
            schedule.step()
            updates += 1
            if released and updates % 100 == 0:
                log(folder, dict(stage="learning", round=rounds + 1, steps=steps, updates=updates,
                                 remaining_updates=updates_per_round - update - 1,
                                 actor_loss=float(actor_loss.detach()), critic_loss=float(critic_loss.detach()),
                                 lambda_value=policy.update_info["lambda"], grad_norm=float(grad_norm)))
        if cost_weight > 0:
            cost_critic_updates += updates_per_round
        rounds += 1
        learner_metrics = {}
        if updates_per_round:
            learner_metrics = dict(actor_loss=float(actor_loss.detach()), critic_loss=float(critic_loss.detach()),
                                   lambda_value=policy.update_info["lambda"], grad_norm=float(grad_norm),
                                   **head_norms)
        log(folder, dict(stage="training", round=rounds, steps=steps, trajectories=trajectories, updates=updates,
                         collection_seconds=collection_seconds, update_seconds=monotonic() - started,
                         replay_size=min(trajectories, len(replay)),
                         positive_cost_steps=positive_cost_steps, cost_critic_updates=cost_critic_updates,
                         effective_cost_critic_weight=cost_weight, **learner_metrics,
                         **metrics(rollout.env, events, budgets)))
        if incremental_replay:
            replay_storage.save_atomic(folder / "policy.pt", policy.state_dict())
        else:
            pending = folder / "policy.pending.pt"
            torch.save(policy.state_dict(), pending)
            pending.replace(folder / "policy.pt")
        if released:
            learner = dict(
                policy=policy.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                **{"lambda": policy.lagrange.lagrangian_multiplier.detach()},
                lambda_optimizer=policy.lagrange.lambda_optimizer.state_dict(),
                environment_rng=rng.bit_generator.state, learner_rng=learner_rng.bit_generator.state,
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(rollout.device),
                progress=(trajectories, steps, updates, rounds, positive_cost_steps, cost_critic_updates),
            )
            if incremental_replay:
                live_start = max(0, trajectories - len(replay))
                start = max(live_start, first_new)
                replay_chunks.append(replay_storage.save_chunk(
                    folder, start, [replay[index % len(replay)] for index in range(start, trajectories)]
                ))
                replay_chunks = [chunk for chunk in replay_chunks if sum(chunk) > live_start]
                learner["replay_chunks"] = replay_chunks
                replay_storage.save_atomic(folder / "learner.pt", learner)
                log(folder, dict(stage="checkpoint", round=rounds, steps=steps, updates=updates,
                                 trajectories=trajectories, positive_cost_steps=positive_cost_steps))
            else:
                learner["replay"] = [(torch.from_numpy(trace), float(budget)) for trace, budget in
                                     replay[:min(trajectories, len(replay))]]
                pending = folder / "learner.pending.pt"
                torch.save(learner, pending)
                pending.replace(folder / "learner.pt")
    return dict(steps=steps, trajectories=trajectories, updates=updates, rounds=rounds,
                positive_cost_steps=positive_cost_steps, cost_critic_updates=cost_critic_updates)


def evaluate(policy, rollout, args, folder):
    released = getattr(args, "profile", "local") == "released"
    evaluation = {}
    cohorts = release.evaluation_cohorts(rollout.env) if released else ("ID", "OOD")
    for stream, cohort in enumerate(cohorts, start=101):
        rng = np.random.default_rng([args.eval_seed, stream])
        seed = key(args.eval_seed, stream)
        if released:
            limits, budgets, seeds = release.scenarios(rollout.env, rng, args.eval_worlds, cohort, seed)
        else:
            limits, budgets, seeds = scenarios(rollout.env, rng, args.eval_worlds, cohort, seed, paired_budgets=True)
        evaluation[cohort] = {}
        for sample in ((True,) if released else (False, True)):
            torch.manual_seed(args.eval_seed + stream)
            trace = rollout(policy, limits, budgets, seeds, sample=sample)
            summary = metrics(rollout.env, rollout.events(trace), budgets)
            if released:
                summary["budget_range"] = release.scenario_parameters(rollout.env, cohort)[1]
                summary["trials"] = len(budgets)
            else:
                summary["by_budget"] = {
                    str(b): metrics(rollout.env, rollout.events(trace[budgets == b]), budgets[budgets == b])
                    for b in BUDGETS
                }
            method = "scared_sample" if sample else "scared_mean"
            evaluation[cohort][method] = summary
            log(folder, dict(stage="evaluation", cohort=cohort, method=method, **summary))
        atomic(folder / f"{cohort.lower()}_results.json", evaluation[cohort])
    return evaluation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--profile", choices=("local", "paper", "released"), default="local")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=20261126)
    p.add_argument("--episodes", type=int)
    p.add_argument("--horizon", type=int)
    p.add_argument("--steps", type=int, default=4_014_080)
    p.add_argument("--train-worlds", type=int)
    p.add_argument("--eval-worlds", type=int, default=96)
    p.add_argument("--updates-per-round", type=int)
    p.add_argument("--extra-updates-per-round", type=int, default=0,
                   help="Add replay updates while preserving the collection schedule of the reference run")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--replay-trajectories", type=int)
    p.add_argument("--legacy-observation-padding", action="store_true",
                   help="Reuse the earlier CRAX observation padding for an ablation")
    p.add_argument("--cost-critic-weight", type=float, default=1.0,
                   help="Multiplier on the cost TD loss within SCARED's critic objective")
    p.add_argument("--cost-critic-wait-for-cost", action="store_true",
                   help="Start cost TD updates when a collected step first has positive cost")
    p.add_argument("--resume", action="store_true", help="Resume a released-profile learner from its saved round")
    p.add_argument("--incremental-replay", action="store_true",
                   help="Save new replay trajectories separately from the learner checkpoint")
    p.add_argument("--no-transformer", action="store_true",
                   help="Replace the released Transformer with a per-step feed-forward encoder")
    args = p.parse_args()
    paper = args.profile == "paper"
    released = args.profile == "released"
    point = args.task == "darkpoint"
    if released:
        recipe = (20 if point else 10, 75 if point else 200, release.TRAIN_WORLDS,
                  release.UPDATES_PER_EPOCH, 32, 100_000)
    elif paper:
        recipe = (20, 75, 20, 1000, 32, 100_000)
    else:
        recipe = (4, 40 if point else 200, 192, 64, 8, 2048)
    defaults = dict(zip(("episodes", "horizon", "train_worlds", "updates_per_round",
                         "batch_size", "replay_trajectories"), recipe, strict=True))
    for field, default in defaults.items():
        if getattr(args, field) is None:
            setattr(args, field, default)
    sizes = (args.episodes, args.horizon, args.steps, args.train_worlds, args.eval_worlds, args.updates_per_round,
             args.batch_size, args.replay_trajectories)
    if min(sizes) < 1 or args.episodes * args.horizon < 2:
        p.error("Each trial needs at least two steps and the run sizes must be positive")
    if args.extra_updates_per_round < 0:
        p.error("Extra replay updates must be nonnegative")
    if args.resume and not released:
        p.error("Learner resume is available with the released profile")
    if args.incremental_replay and not released:
        p.error("Incremental replay is available with the released profile")
    if args.no_transformer and not released:
        p.error("The feed-forward comparison uses the released profile")
    if not np.isfinite(args.cost_critic_weight) or args.cost_critic_weight < 0:
        p.error("Cost critic loss weight must be finite and nonnegative")
    upstream_root = Path(scared.__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "-C", str(upstream_root), "rev-parse", "HEAD"], text=True).strip()
    if commit != SCARED_COMMIT:
        raise RuntimeError(f"Expected SCARED at {SCARED_COMMIT}, got {commit}")
    folder = args.run_dir.resolve()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    env = (release.ReleasedDarkPoint(args.episodes, args.horizon) if released and point
           else make_task(args.task, args.episodes, args.horizon, signed_budget=paper or released))
    rollout = TrialRollout(env, device, legacy_observation_padding=args.legacy_observation_padding, released=released)
    policy = build_agent(env, device, paper=paper, released=released, no_transformer=args.no_transformer)
    if (args.cost_critic_weight != 1.0 or args.cost_critic_wait_for_cost) and not hasattr(policy, "cost_critic_weight"):
        p.error("Nondefault cost critic updates require tools/patches/scared_cost_critic_weight.patch")
    config = dict(vars(args), run_dir=str(folder), scared_commit=commit, agent_sha256=sha(scared.__file__),
                  crax_version=importlib.metadata.version("crax-bench"), jax_version=jax.__version__,
                  backend=env.base.backend,
                  torch_version=str(torch.__version__), torch_device=torch.cuda.get_device_name(device),
                  budgets=BUDGETS, train_ranges=TRAIN_RANGES, id_limits=ID_LIMITS, ood_range=OOD_RANGE,
                  learner_reward_scale=rollout.reward_multiplier * env.reward_scale, learning_rate=LEARNING_RATE,
                  signed_budget=paper or released or point,
                  warmup_updates=WARMUP_UPDATES, lambda_rate=LAMBDA_RATE,
                  transformer=dict(dim=64, heads=8, layers=4, attention="sdpa"))
    if released:
        for field in ("budgets", "train_ranges", "id_limits", "ood_range"):
            config.pop(field)
        config.update(
            transformer=dict(dim=256, heads=8, layers=3, attention="sdpa", tstep_hidden=512),
            optimizer="AdamW", weight_decay=1e-3,
            updates_per_1000_decisions=1000 * (args.updates_per_round + args.extra_updates_per_round)
            / (args.train_worlds * rollout.steps),
            reward_target_multiplier=policy.reward_multiplier, cost_target_multiplier=policy.cost_multiplier,
            scenario_parameters={cohort: release.scenario_parameters(env, cohort) for cohort in
                                 ("train", *release.evaluation_cohorts(env))},
            eval_action_sampling=True, critic_activation_checkpoint=True,
        )
        if point:
            config.update(point=dict(physics_timestep=env.physics_timestep, frames_per_cost=env.physics_frames,
                                     action_repeats=env.action_repeats, hazards=env.hazard_count,
                                     goal_radius=env.goal_radius, hazard_radius=env.hazard_radius,
                                     scene="CRAX Point with sparse goal and hazard checks"))
    elif point:
        for name in ("train_ranges", "id_limits", "ood_range"):
            config.pop(name)
    config.pop("no_transformer")
    if args.no_transformer:
        config.pop("transformer")
        config["trajectory_encoder"] = dict(type="feedforward", dim=256, layers=3, ff_dim=1024,
                                            dropout=0.05, history="previous action and reward only")
    config.pop("resume")
    config.pop("incremental_replay")
    if args.incremental_replay:
        config["replay_storage"] = "incremental"
    if args.resume:
        previous = json.loads((folder / "config.json").read_text())
        before = {k: v for k, v in previous.items() if k not in {"steps", "replay_storage"}}
        after = {k: v for k, v in config.items() if k not in {"steps", "replay_storage"}}
        if json.dumps(before, sort_keys=True) != json.dumps(after, sort_keys=True):
            p.error("Resume requires the saved protocol, except for the decision target and replay storage")
        if not (folder / "learner.pt").is_file():
            p.error("The run has no completed learner round")
    else:
        folder.mkdir(parents=True, exist_ok=False)
    atomic(folder / "config.json", config)
    log(folder, dict(stage="startup", task=args.task, episode_horizon=args.horizon))
    training = train(policy, rollout, args, folder)
    if released:
        torch.cuda.empty_cache()
    evaluation = evaluate(policy, rollout, args, folder)
    atomic(folder / "result.json", dict(completed=True, config=config, training=training, metrics=evaluation,
                                        checkpoint_sha256=sha(folder / "policy.pt")))
    log(folder, dict(stage="complete", **training))


if __name__ == "__main__":
    main()
