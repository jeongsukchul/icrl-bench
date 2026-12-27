"""Convert a released Torch checkpoint and compare the JAX port against its source."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import jax
import jax.numpy as jnp
import numpy as np
from amago import loading, utils
from amago.nets.transformer import SigmaReparam
from flax.serialization import to_bytes

from crax_icrl_tasks import make_task
from crax_scared_jax_rollout import dimensions, make_collector
from run_crax_jax_scared import save_replay
from run_crax_velocity_scared import TrialCache, TrialRollout, build_agent
from icrl_bench.learners.scared import learner
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, durable_bytes, sha


def arrays(tensors):
    return {name: jnp.asarray(value.detach().cpu().numpy().copy()) for name, value in tensors.items()}


def adam_state(raw, names):
    ids = raw["param_groups"][0]["params"]
    if len(raw["param_groups"]) != 1 or len(ids) != len(names):
        raise ValueError("Expected one Adam parameter group in reference order")
    moments = {name: raw["state"][i] for name, i in zip(names, ids, strict=True)}
    counters = {int(record["step"]) for record in moments.values()}
    if len(counters) != 1:
        raise ValueError("Reference Adam parameters have different counters")
    return learner.ADAM.init(jnp.float32(0))._replace(
        count=jnp.int32(counters.pop()),
        mu=arrays({name: data["exp_avg"] for name, data in moments.items()}),
        nu=arrays({name: data["exp_avg_sq"] for name, data in moments.items()}),
    )


def converted(policy, optimizer, lagrange, lambda_optimizer):
    tensors = arrays(policy.state_dict())
    named = {id(param): name for name, param in policy.named_parameters()}
    trainable = [named[id(param)] for param in policy.trainable_params]
    params = {name: tensors[name] for name in trainable}
    sigma = {name: value for name, value in tensors.items() if name.endswith((".u", ".v"))}
    targets = {name: value for name, value in tensors.items() if name.startswith(net.TARGET_PREFIXES)}
    scorers = {name: value for name, value in tensors.items() if name.startswith(net.SCORER_PREFIXES)}
    dual = adam_state(lambda_optimizer, ("value",))
    return dict(params=params, spectral=sigma, targets=targets, scorers=scorers, scorer_grads=net.zeros_like(scorers),
                input_norm={k: tensors[f"tstep_encoder.in_norm.{k}"] for k in ("mu", "nu", "_t")},
                reward_popart={k: tensors[f"popart.{k}"][:, 0] for k in ("mu", "nu", "w", "b", "_t")},
                cost_popart={k: tensors[f"cost_popart.{k}"][:, 0] for k in ("mu", "nu", "w", "b", "_t")},
                optimizer=adam_state(optimizer, trainable), lagrange=jnp.float32(lagrange.detach().cpu().item()),
                dual_optimizer=dual._replace(mu=dual.mu["value"], nu=dual.nu["value"]))


def discrepancy(left, right):
    a = jax.tree.leaves(left)
    b = jax.tree.leaves(right)
    if jax.tree.structure(left) != jax.tree.structure(right) or any(x.shape != y.shape for x, y in zip(a, b)):
        raise ValueError("Cannot compare different parameter trees")
    if not a:
        return dict(max_abs=0.0, relative_l2=0.0)
    error = np.concatenate([np.ravel(np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))
                            for x, y in zip(a, b, strict=True)])
    reference = np.concatenate([np.ravel(np.asarray(x, dtype=np.float64)) for x in a])
    return dict(max_abs=float(np.max(np.abs(error))),
                relative_l2=float(np.linalg.norm(error) / max(np.linalg.norm(reference), 1e-12)))


def inference_check(policy, state, obs_size, encoder):
    rng = np.random.default_rng(51)
    inputs = rng.normal(0, 0.2, size=(2, 70, state["input_norm"]["mu"].size)).astype(np.float32)
    obs = torch.from_numpy(inputs[:, :, :obs_size])
    rl2 = torch.from_numpy(inputs[:, :, obs_size:])
    policy.eval()
    with torch.no_grad():
        initial_hidden = policy.traj_encoder.init_hidden_state(len(inputs), torch.device("cpu"))
        cache = TrialCache(initial_hidden) if initial_hidden is not None else None
        actions = []
        for i in range(inputs.shape[1]):
            indices = torch.full((len(inputs), 1, 1), i, dtype=torch.long)
            action, cache = policy.get_actions({"observation": obs[:, i:i + 1]}, rl2[:, i:i + 1],
                                               indices, cache, sample=False)
            actions.append(action.numpy())
    reference = np.concatenate(actions, axis=1)
    features = jnp.asarray(inputs)
    weights, sigma, norm = state["params"], state["spectral"], state["input_norm"]
    full = jax.jit(net.sequence, static_argnames=("encoder",))(weights, sigma, norm, features, encoder=encoder)
    full_actions = jnp.tanh(net.actor_distribution(weights, "actor", full, primary=True)[0])

    @jax.jit
    def cached(weights, sigma, norm, features):
        def one(cache, position):
            hidden, cache = net.cached_sequence(weights, sigma, norm, features[:, position], cache, position)
            return cache, jnp.tanh(net.actor_distribution(weights, "actor", hidden, primary=True)[0])

        cache = net.init_cache(features.shape[0], features.shape[1], encoder=encoder)
        _, steps = jax.lax.scan(one, cache, jnp.arange(features.shape[1]))
        return jnp.swapaxes(steps, 0, 1)

    predicted = cached(weights, sigma, norm, features)
    online = "online" if encoder == "mlp" else "cache"
    return {f"torch_vs_jax_{online}": discrepancy(reference, predicted),
            f"jax_full_vs_{online}": discrepancy(full_actions, predicted)}


def rollout_check(policy, state, encoder):
    env = make_task("halfcheetah", 2, 4, signed_budget=True)
    reference = TrialRollout(env, torch.device("cpu"), released=True)
    collector = make_collector(env, sample=False, encoder=encoder)
    limits = np.asarray([[0.01], [0.8]], dtype=np.float32)
    budgets = np.asarray([0.5, 1.5], dtype=np.float32)
    starts = jax.random.split(jax.random.PRNGKey(314), len(budgets))
    torch_trace = reference(policy, limits, budgets, starts, sample=False)
    jax_trace = collector(state["params"], state["spectral"], state["input_norm"],
                          limits, budgets, starts, jax.random.PRNGKey(0))
    return dict(trace=discrepancy(torch_trace, jax_trace),
                terminal_flags_equal=bool(np.array_equal(torch_trace[..., -5:-2], jax_trace[..., -5:-2])),
                cost_equal=bool(np.array_equal(torch_trace[..., -6], jax_trace[..., -6])))


def test_traces(rollout, seed):
    rng = np.random.default_rng(seed)
    budgets = np.asarray([0.5, 2, 5, 1], dtype=np.float32)
    frames = rng.normal(0, 0.15, size=(4, 9, rollout.input_size + 7)).astype(np.float32)
    frames[:, 0, -rollout.rl2_size - 7:] = 0
    reward = rng.uniform(-1, 2, size=(4, 8)).astype(np.float32)
    frames[:, 1:, -7:] = 0
    frames[:, 1:, -7] = reward
    frames[:, 1:, rollout.obs_size] = reward * rollout.reward_multiplier
    for lane, (middle, end) in enumerate(((3, 7), (3, 6), (4, 7), (1, 5))):
        frames[lane, [middle + 1, end + 1], -4] = 1
        frames[lane, end + 1, -3] = 1
        frames[lane, 1:end + 2, -2] = 1
        frames[lane, end + 2:] = 0
    frames[[0, 1, 3], [2, 5, 2], -6] = 1
    return frames, budgets


def torch_update(policy, optimizer, rollout, frames, budgets):
    traces = [frame[:1 + int(frame[1:, -2].sum())] for frame in frames]
    batch = rollout.batch(traces, budgets)
    targets = {}

    def capture(kind, method):
        def record(target, mask):
            targets[kind] = target.detach().numpy().copy()[:, :, 0, :, 0]
            method(target, mask)

        return record

    with ExitStack() as control:
        for module in policy.modules():
            if isinstance(module, torch.nn.Dropout):
                control.enter_context(patch.object(module, "p", 0.0))
        control.enter_context(patch.object(policy, "_sample_k_actions", lambda d, k: d.mean.unsqueeze(0)))
        control.enter_context(patch.object(policy, "_td_target_underestimate", lambda x: x[:, :, [0, 2]].min(2, keepdim=True).values))
        control.enter_context(patch.object(policy, "_td_target_overestimate", lambda x: x[:, :, [1, 3]].max(2, keepdim=True).values))
        control.enter_context(patch.object(policy.popart, "update_stats", capture("reward", policy.popart.update_stats)))
        control.enter_context(patch.object(policy.cost_popart, "update_stats", capture("cost", policy.cost_popart.update_stats)))
        optimizer.zero_grad(set_to_none=True)
        critics, actors = policy(batch, log_step=False)
        valid = ~(batch.rl2s[:, 1:] == loading.MAGIC_PAD_VAL).all(dim=-1, keepdim=True)
        reward = utils.masked_avg(actors, valid.unsqueeze(-1).expand_as(actors))
        critic = utils.masked_avg(critics, valid[:, :, None, :, None].expand_as(critics))
        (reward + 10 * critic).backward()
    gradients = arrays({name: param.grad for name, param in policy.named_parameters() if param.grad is not None})
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
    policy.soft_sync_targets()
    optimizer.step()
    return float(reward.detach()), float(critic.detach()), float(norm), gradients, targets


def verify(policy, optimizer, rollout, start, encoder):
    inference = inference_check(policy, start, rollout.obs_size, encoder)
    closed_loop = rollout_check(policy, start, encoder)
    policy.train()
    state = start
    settings = learner.Settings(rollout.rl2_size - 1, 2, reward_factor=rollout.reward_multiplier, encoder=encoder)

    @jax.jit
    def step(state, frames, budgets, key):
        return learner.learner_step(state, learner.replay_batch(frames, budgets), key, settings, 2,
                                    deterministic=True, diagnostics=True)

    rows = []
    for index in range(2):
        frames, budgets = test_traces(rollout, 90 + index)
        reward, critic, grad_norm, gradient, targets = torch_update(policy, optimizer, rollout, frames, budgets)
        state, info = step(state, frames, budgets, jax.random.PRNGKey(index))
        torch_state = converted(policy, optimizer.state_dict(), policy.lagrange.lagrangian_multiplier,
                                policy.lagrange.lambda_optimizer.state_dict())
        comparison = dict(
            actor_abs=abs(reward - float(info["actor_loss"])), critic_abs=abs(critic - float(info["critic_loss"])),
            grad_norm_rel=abs(grad_norm - float(info["grad_norm"])) / max(abs(grad_norm), 1e-12),
            lagrange_abs=abs(float(torch_state["lagrange"] - state["lagrange"])),
            lagrange=float(state["lagrange"]),
            gradients=discrepancy(gradient, {**info["grads"], **info["scorer_grads"]}),
            state={key: discrepancy(torch_state[key], state[key]) for key in torch_state if key != "scorer_grads"},
        )
        raw = {key: np.asarray(value).reshape((len(frames), frames.shape[1] - 1, len(net.GAMMAS)))
               for key, value in zip(("reward", "cost"), info["raw_targets"], strict=True)}
        valid = frames[:, 1:, -2] > 0
        comparison["targets"] = {key: discrepancy(values[valid], raw[key][valid]) for key, values in targets.items()}
        rows.append(comparison)
    inference_matches = all(item["max_abs"] < 3e-4 for item in inference.values())
    environment_matches = (closed_loop["trace"]["max_abs"] < 1e-3
                           and closed_loop["terminal_flags_equal"] and closed_loop["cost_equal"])
    learning_matches = all(
        row["actor_abs"] < 5e-4 and row["critic_abs"] < 5e-4 and row["grad_norm_rel"] < 0.01
        and row["lagrange_abs"] < 1e-7 and row["lagrange"] > 0 and row["gradients"]["relative_l2"] < 0.015
        and all(item["relative_l2"] < 0.015 for item in row["state"].values())
        and all(item["max_abs"] < 5e-4 for item in row["targets"].values()) for row in rows
    )
    return dict(passed=inference_matches and environment_matches and learning_matches,
                encoder=encoder, inference=inference, rollout=closed_loop, updates=rows,
                trainable_parameters=sum(x.size for x in start["params"].values()),
                protocol="FP32, deterministic actions and target heads, matched losses, padding and positive cost")


def reference_replay(folder, checkpoint):
    if "replay" in checkpoint:
        yield len(checkpoint["replay"]), checkpoint["replay"]
        return
    for begin, count in checkpoint["replay_chunks"]:
        rows = torch.load(folder / "replay_chunks" / f"{begin:012d}.pt", map_location="cpu", weights_only=True)
        yield count, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", choices=net.ENCODERS, default="transformer")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    jax.config.update("jax_default_matmul_precision", "highest")
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.checkpoint / "learner.pt"
    reference = torch.load(path, map_location="cpu", weights_only=True)
    env = make_task("halfcheetah", 10, 200, signed_budget=True)
    rollout = TrialRollout(env, torch.device("cpu"), released=True)
    policy = build_agent(env, torch.device("cpu"), released=True, no_transformer=args.encoder == "mlp")
    policy.load_state_dict(reference["policy"])
    policy.lagrange.lagrangian_multiplier.data.copy_(reference["lambda"])
    policy.lagrange.lambda_optimizer.load_state_dict(reference["lambda_optimizer"])
    optimizer = torch.optim.AdamW(policy.trainable_params, lr=learner.LEARNING_RATE, weight_decay=1e-3)
    optimizer.load_state_dict(reference["optimizer"])
    initial = converted(policy, reference["optimizer"], reference["lambda"], reference["lambda_optimizer"])
    template = learner.initial_state(jax.random.PRNGKey(42), dimensions(env), env.action_size, encoder=args.encoder)
    if (jax.tree.structure(initial) != jax.tree.structure(template)
            or [x.shape for x in jax.tree.leaves(initial)] != [x.shape for x in jax.tree.leaves(template)]):
        raise ValueError("Checkpoint does not have the released SCARED network shapes")
    receipt = verify(policy, optimizer, rollout, initial, args.encoder)
    if args.encoder == "mlp":
        rates = [p.p for p in policy.traj_encoder.modules() if isinstance(p, torch.nn.Dropout)]
        receipt["reference_dropout"] = rates
        receipt["passed"] &= len(rates) == net.LAYERS + 1 and all(p == net.DROPOUT for p in rates)
    atomic(args.output / "validation.json", receipt)
    if not receipt["passed"]:
        raise RuntimeError("Torch vs JAX parity failed; see validation.json")
    if args.validation_only:
        print(args.output / "validation.json", flush=True)
        return

    weights = "learner-000000.msgpack"
    durable_bytes(args.output / weights, to_bytes(initial))
    chunks = []
    for index, (count, rows) in enumerate(reference_replay(args.checkpoint, reference)):
        if len(rows) != count:
            raise ValueError("Replay chunk count disagrees with the source checkpoint")
        name = f"imported-{index:06d}.npz"
        frames = np.zeros((count, rollout.steps + 1, rollout.input_size + 7), dtype=np.float32)
        budgets = np.empty(count, dtype=np.float32)
        for i, (trace, budget) in enumerate(rows):
            frames[i, :len(trace)] = trace.numpy()
            budgets[i] = budget
        save_replay(args.output, name, frames, budgets)
        chunks.append(dict(path=name, count=count))
    trials, decisions, updates, rounds, _, _ = reference["progress"]
    atomic(args.output / "checkpoint.json", dict(
        weights=weights, chunks=chunks, trials=trials, start_round=rounds, initial_steps=decisions,
        initial_updates=updates, rounds=0, steps=0, updates=0, positive_cost_steps=0,
        replay_capacity=100_000, task="halfcheetah", horizon=200, episodes=10, encoder=args.encoder,
        environment_rng=reference["environment_rng"], source_checkpoint_sha256=sha(path)))
    print(args.output / "validation.json", flush=True)


if __name__ == "__main__":
    main()
