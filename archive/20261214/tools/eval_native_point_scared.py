"""Evaluate upstream SCARED weights on the common pinned native Point scenarios."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import torch

from crax_native_point import NativeDarkPoint
from run_crax_explicit_icrl import evaluate
from icrl_bench.learners.scared import model as net
from icrl_bench.artifacts import atomic, sha


def load_policy(checkpoint, action_size):
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tensors = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in raw.items()}
    keys = ("tstep_encoder.", "traj_encoder.", "actor.")
    params = {k: jnp.asarray(v.float().numpy()) for k, v in tensors.items() if k.startswith(keys)}
    spectral = {k: v for k, v in params.items() if k.endswith((".u", ".v"))}
    norm = {k: params[f"tstep_encoder.in_norm.{k}"] for k in ("mu", "nu", "_t")}
    net.WIDTH = params[f"{net.TFORMER}.norm.norm.weight"].size
    net.LAYERS = sum(k.endswith(".attention_layer.head_scaler") for k in params)
    layer = net.layer_prefix(0)
    net.HEADS = params[f"{layer}.attention_layer.head_scaler"].shape[-2]
    net.FF_WIDTH = params[f"{layer}.ff1.weight"].shape[0]
    if (params["actor.base.out_layer.bias"].size != 2 * action_size * len(net.GAMMAS)
            or norm["mu"].size != 1 + 23 + 1 + action_size):
        raise ValueError("Unexpected upstream Point model or action layout")
    return dict(params=params, spectral=spectral, input_norm=norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--train-steps", type=int, default=300_000)
    parser.add_argument("--updates", type=int, default=10_000)
    parser.add_argument("--eval-worlds", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    task = NativeDarkPoint(20, 75)
    model = load_policy(args.checkpoint, task.action_size)
    result = SimpleNamespace(run_dir=args.run_dir, method="scared", block_steps=16, eval_worlds=args.eval_worlds,
                             eval_batch=20, eval_cohorts=("OOD", "release_test"), episodes=None, horizon=None)
    result.run_dir.mkdir(exist_ok=True, parents=True)
    baseline = dict(config=dict(eval_worlds=100, eval_seed=20261126), metrics={})
    collector = task.make_collector(16, scared=True)
    values = evaluate(result, task, model, baseline, collector=collector)
    atomic(result.run_dir / "result.json", dict(completed=True, steps=args.train_steps, updates=args.updates,
           checkpoint_sha256=sha(args.checkpoint), architecture=dict(width=net.WIDTH, heads=net.HEADS,
           layers=net.LAYERS, ff_width=net.FF_WIDTH), metrics=values))


if __name__ == "__main__":
    main()
