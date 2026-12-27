"""Closed-loop matched reset and history-retaining inference tests."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from flax.serialization import from_bytes
from xland_trials import DEST, SOURCE, load_model

from icrl_bench.artifacts import sha
from icrl_bench.envs.xland import BLOCKS, T, data
from icrl_bench.imitation.xland_posterior import METHODS, init, predictor
from icrl_bench.pipelines.xland import encode, runner


def evaluate(seed, method):
    folder = DEST / str(seed) / method
    cfg = json.loads((folder / "config.json").read_text())
    assert cfg["teacher"] == sha(SOURCE / "teacher" / str(seed) / "policy-920.msgpack")
    teacher = load_model(seed, "teacher")
    dummy = init(jax.random.PRNGKey(seed), method, jnp.zeros((1, T, 540)), jnp.ones((1, T), bool))
    path = folder / "model.msgpack"
    model = from_bytes((dummy, jnp.zeros(64), jnp.ones(64)), path.read_bytes())
    infer = predictor(method)

    def policy(ctx, seq, valid, i, key):
        weights, retain = ctx
        # For independent resets, start at the training BOS with no previous episode transition.
        base = i - i % BLOCKS
        idx = base + jnp.arange(T)
        current = seq[jnp.minimum(idx, T - 1)].at[0, :369].set(0)
        mask = valid[jnp.minimum(idx, T - 1)] & (idx <= i)
        return infer(
            weights,
            jnp.where(retain, seq, current),
            jnp.where(retain, valid, mask),
            jnp.where(retain, i, i % BLOCKS),
            key,
        )

    run = runner(policy)
    for split in ["ID", "OOD"]:
        rs = data(SOURCE, split)
        with np.load(SOURCE / "eval-920" / f"{split}-{seed}.npz") as ref:
            keys = ref["keys"]
        noise = jax.random.split(jax.random.PRNGKey(2026121308), len(keys))
        target = encode(teacher, rs)
        out = {}
        for retain, label in [(True, "history"), (False, "reset")]:
            _, m, r, lengths, z = run(
                rs, keys, teacher["actor_critic"], jnp.zeros_like(target), (model, jnp.array(retain)), noise
            )
            err = ((z - target[:, None]) ** 2).mean(-1)
            r, lengths, err, m = map(np.asarray, (r, lengths, err, m))
            assert np.isfinite(err).all() and np.all((lengths >= 1) & (lengths <= 243))
            np.testing.assert_allclose(r, (r > 0) * (1 - 0.9 * lengths / 243), atol=2e-6)
            assert np.all(m[:, ::BLOCKS])
            out[label + "_return"] = r
            out[label + "_length"] = lengths
            out[label + "_mse"] = err[:, ::BLOCKS]
            out[label + "_valid"] = m
            print(
                seed,
                method,
                split,
                label,
                r.mean(),
                (r > 0).mean(),
                r[:, 0].mean(),
                r[:, -1].mean(),
                flush=True,
            )
        for field in ("return", "length", "mse"):
            np.testing.assert_array_equal(out["history_" + field][:, 0], out["reset_" + field][:, 0])
        tmp = folder / f"{split}.tmp.npz"
        np.savez_compressed(tmp, keys=keys, noise=noise, model_sha=sha(path), **out)
        tmp.replace(folder / f"{split}.npz")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    args = p.parse_args()
    evaluate(args.seed, args.method)
