"""Fit RMA, direct-z FM, and Teacher Q using a frozen native PPO-Lag policy."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from run_crax_velocity import BUDGETS, evaluate, fit_rma, train_ppo_teacher
from icrl_bench.artifacts import atomic, durable_bytes, sha
from icrl_bench.envs.crax.velocity_trial import VelocityTrial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    opts = parser.parse_args()
    base = json.loads((opts.source / "result.json").read_text())
    source = opts.source / "policy.msgpack"
    protocol = base["protocol"]
    cfg = protocol["config"]
    if cfg["algorithm"] != "ppo_lag" or protocol["budgets"] != list(BUDGETS):
        raise ValueError("Use the native SafeVelocity PPO-Lag experiment with matching budgets")
    if sha(source) != base["policy_sha256"]:
        raise ValueError("Native policy checkpoint differs from the source evaluation")
    args = SimpleNamespace(
        seed=cfg["seed"], eval_seed=cfg["eval_seed"], eval_worlds=cfg["eval_worlds"],
        horizon=cfg["horizon"], episodes=cfg["episodes"], worlds=32, batch_size=16,
        updates=16, adapter_rounds=12, flow_rounds=12, flow_updates=1536,
        hold_steps=10, ode_steps=16, particles=8, cost_scale=0.05,
    )
    env = VelocityTrial(cfg["task"], cfg["episodes"], cfg["horizon"], reward_scale=protocol["reward_scale"])
    receipt = dict(
        native_protocol=protocol, source=str(opts.source.resolve()), source_sha256=base["policy_sha256"],
        adaptation=vars(args), scenario_offset=101,
    )
    path = opts.output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != receipt:
        raise ValueError("Output folder contains a different native Teacher comparison")
    atomic(path, receipt)
    motor = opts.output / "ppo_policy.msgpack"
    if motor.exists() and sha(motor) != base["policy_sha256"]:
        raise ValueError("Cached Teacher differs from the native policy checkpoint")
    if not motor.exists():
        durable_bytes(motor, source.read_bytes())
    teacher, agent = train_ppo_teacher(env, args, opts.output)
    rma = fit_rma(env, args, opts.output, agent, teacher)
    metrics = evaluate(env, args, opts.output, agent, teacher, None, None, rma, scenario_offset=101)
    atomic(opts.output / "result.json", dict(protocol=receipt, metrics=metrics))
    print(opts.output / "result.json", flush=True)


if __name__ == "__main__":
    main()
