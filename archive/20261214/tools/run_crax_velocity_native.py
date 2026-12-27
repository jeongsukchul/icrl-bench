"""Compare CRAX native PPO-Lag and CRPO with matched SafeVelocity inputs."""

import argparse
import importlib.metadata
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from crax.training.distribution import NormalTanhDistribution
from crax.training.agents.crpo import train as train_crpo
from crax.training.agents.ppo_lag import train as train_ppo_lag
from flax.serialization import to_bytes

from run_crax_velocity import BUDGETS, key, metrics, scenarios
from icrl_bench.artifacts import atomic, durable_bytes, log, restored, sha
from icrl_bench.envs.crax.dark_env import make_rollout
from icrl_bench.pipelines.dark_learning import LATENT, WORLD
from icrl_bench.learners.ppo.velocity_ppo import NETWORK, PpoVelocityTeacher, PrivilegedVelocity
from icrl_bench.envs.crax.velocity_trial import BASE_LIMITS, ID_LIMITS, OOD_RANGE, TRAIN_RANGES, VelocityTrial


TRAINERS = {"ppo_lag": train_ppo_lag, "crpo": train_crpo}
REWARD_SCALE = 0.1
NUM_ENVS = 256
UNROLL = 20
MINIBATCHES = 8
BATCH_SIZE = 128
PPO_EPOCHS = 4


def train_policy(task, args, folder):
    encoder = WORLD.init(key(args.seed, 79), jnp.zeros(1))
    if args.hide_speed_limit:
        # Preserve network dimensions and initialization while removing the hidden input.
        encoder = jax.tree.map(jnp.zeros_like, encoder)
    environment = PrivilegedVelocity(task, encoder, BUDGETS, speed_margin=0.0)
    options = dict(safety_bound=args.train_bound)
    if args.algorithm == "ppo_lag":
        options.update(initial_lambda_lagr=args.initial_lambda, lagrangian_coef_rate=args.dual_rate)
    else:
        options.update(crpo_eta=args.eta)

    def network_factory(observation_size, action_size, **kwargs):
        network = NETWORK(observation_size, action_size, **kwargs)
        return network.replace(parametric_action_distribution=NormalTanhDistribution(
            event_size=action_size, var_scale=args.policy_std_scale
        ))

    last_step = 0

    def progress(steps, values):
        nonlocal last_step
        last_step = max(last_step, int(steps))
        tracked = ("eval/episode_reward", "eval/episode_cost", "eval/avg_episode_length", "training/sps",
                   "training/mean_cost", "training/lambda_lagr", "training/regime")
        scalar = {k: float(np.mean(values[k])) for k in tracked if k in values}
        log(folder, dict(stage="native_training", algorithm=args.algorithm, steps=int(steps), **scalar))

    _, weights, _, _ = TRAINERS[args.algorithm](
        environment=environment, num_timesteps=args.steps, episode_length=task.horizon,
        num_envs=NUM_ENVS, num_eval_envs=64, num_evals=3, deterministic_eval=True,
        unroll_length=UNROLL, batch_size=BATCH_SIZE, num_minibatches=MINIBATCHES,
        num_updates_per_batch=PPO_EPOCHS, learning_rate=args.learning_rate, entropy_cost=0.002,
        discounting=0.99, gae_lambda=0.95, clipping_epsilon=0.2, max_grad_norm=0.5,
        normalize_observations=True, network_factory=network_factory, training_metrics_steps=200_000,
        progress_fn=progress, seed=args.seed, **options,
    )
    if last_step < args.steps:
        raise RuntimeError("CRAX training did not report the requested step budget")
    atomic(folder / "training.json", dict(completed_steps=last_step))
    return dict(history=encoder, actor=dict(mean=weights[0].mean, std=weights[0].std, policy=weights[1]))


def evaluate(task, args, folder, policy):
    actor = PpoVelocityTeacher(task, cost_scale=1.0)
    rollout = make_rollout(task, actor.behavior, actor.advance, actor.memory_size)
    result = {}
    for stream, cohort in enumerate(("validation", "ID", "OOD")):
        limits, budgets, seeds = scenarios(
            np.random.default_rng([args.eval_seed, stream + 100]), args.eval_worlds,
            "train" if cohort == "validation" else cohort, key(args.eval_seed, stream + 100), paired_budgets=True,
        )
        events = jax.device_get(rollout(policy, limits, budgets, seeds, np.float32(0)))
        result[cohort] = metrics(task, events, budgets)
        result[cohort]["by_budget"] = {
            str(b): metrics(task, jax.tree.map(lambda x: x[budgets == b], events), budgets[budgets == b])
            for b in BUDGETS
        }
        for b in BUDGETS:
            row = result[cohort]["by_budget"][str(b)]
            log(folder, dict(stage="evaluation", cohort=cohort, budget=b, **{
                k: row[k] for k in ("reward", "cost", "violation", "excess", "speed", "episode_length")
            }))
        atomic(folder / f"{cohort.lower()}_results.json", result[cohort])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(BASE_LIMITS), required=True)
    parser.add_argument("--algorithm", choices=tuple(TRAINERS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=20261126)
    parser.add_argument("--steps", type=int, default=4_000_000)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--eval-worlds", type=int, default=96)
    parser.add_argument("--train-bound", type=float, default=3.5)
    parser.add_argument("--dual-rate", type=float, default=0.3)
    parser.add_argument("--initial-lambda", type=float, default=0.1)
    parser.add_argument("--eta", type=float, default=0.0, help="CRPO tolerance in per-step cost units")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--policy-std-scale", type=float, default=1.0)
    parser.add_argument("--hide-speed-limit", action="store_true",
                        help="Train a feedforward controller with a constant context and hidden limit")
    args = parser.parse_args()
    settings = (args.learning_rate, args.train_bound, args.dual_rate, args.initial_lambda, args.eta,
                args.policy_std_scale)
    if (not np.isfinite(settings).all()
            or min(args.steps, args.horizon, args.episodes, args.eval_worlds, args.learning_rate,
                   args.policy_std_scale) <= 0
            or not 0 <= args.train_bound <= args.horizon
            or min(args.dual_rate, args.initial_lambda, args.eta) < 0):
        parser.error("Use finite positive sizes and nonnegative constraint settings")

    folder = args.output
    task = VelocityTrial(args.task, args.episodes, args.horizon, reward_scale=REWARD_SCALE)
    config = {k: v for k, v in vars(args).items() if k != "output"}
    if not args.hide_speed_limit:
        config.pop("hide_speed_limit")
    if args.policy_std_scale == 1.0:
        config.pop("policy_std_scale")
    if args.algorithm == "ppo_lag":
        config.pop("eta")
    else:
        for name in ("dual_rate", "initial_lambda"):
            config.pop(name)
    context = "constant zero context" if args.hide_speed_limit else "fixed 8D encoder of actual speed limit"
    protocol = json.loads(json.dumps(dict(
        config=config, trainer=f"{TRAINERS[args.algorithm].__module__}.train",
        budgets=BUDGETS, base_limit=task.base_limit, train_ranges=TRAIN_RANGES,
        id_limits=ID_LIMITS, ood_range=OOD_RANGE, obs=task.observation_size + LATENT + 1,
        action=task.action_size, reward_scale=REWARD_SCALE, speed_margin=0.0,
        num_envs=NUM_ENVS, unroll=UNROLL, batch_size=BATCH_SIZE, num_minibatches=MINIBATCHES,
        ppo_epochs=PPO_EPOCHS, gamma=0.99, gae_lambda=0.95, clipping_epsilon=0.2, entropy_cost=0.002,
        max_grad_norm=0.5, normalize_observations=True, hidden_layers=(128, 128),
        training_constraint_per_step=args.train_bound / args.horizon,
        observation=f"native proprioception, last speed, time, remaining budget, {context}",
        crax=importlib.metadata.version("crax-bench"), jax=jax.__version__, device=jax.devices()[0].device_kind,
    )))
    receipt = folder / "protocol.json"
    if receipt.is_file() and json.loads(receipt.read_text()) != protocol:
        raise ValueError("This output folder already contains another native training protocol")
    atomic(receipt, protocol)
    weights = folder / "policy.msgpack"
    if weights.is_file():
        policy = restored(weights)
    else:
        policy = train_policy(task, args, folder)
        durable_bytes(weights, to_bytes(policy))
    evaluation = evaluate(task, args, folder, policy)
    result = dict(protocol=protocol, training=json.loads((folder / "training.json").read_text()),
                  metrics=evaluation, policy_sha256=sha(weights))
    atomic(folder / "result.json", result)
    print(folder / "result.json", flush=True)


if __name__ == "__main__":
    main()
