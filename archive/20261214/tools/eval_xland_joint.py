"""Evaluate matched trial histories versus clearing the same network at every reset."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from train_xland_joint import ROOT
from xland_trials import SOURCE

from icrl_bench.artifacts import atomic, restored, sha
from icrl_bench.envs.xland import BLOCKS, T, data
from icrl_bench.imitation.xland_posterior import draw
from icrl_bench.learners.ppo.xland_joint import TRAIN_ARMS, code, readout
from icrl_bench.pipelines.xland import runner


def evaluate(seed, arm, root=ROOT):
    folder = root / arm / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    marginal = arm == "fm_mix16"
    if marginal:
        arm = "fm"
    path = root / arm / str(seed) / "model.msgpack"
    if marginal:
        atomic(
            folder / "evaluation.json",
            dict(checkpoint=str(path), model_sha=sha(path), particles=16, aggregate="action_probability"),
        )
    params = restored(path)

    def policy(ctx, seq, valid, i, key):
        p, retain = ctx
        start = i - i % BLOCKS
        ix = start + jnp.arange(T)
        idx = jnp.minimum(ix, T - 1)
        isolated = seq[idx].at[0, :369].set(0.0)
        tokens = jnp.where(retain, seq, isolated)
        mask = jnp.where(retain, valid, valid[idx] & (ix <= i))
        pos = jnp.where(retain, i, i % BLOCKS)
        h, z, _, _ = code(p, arm, tokens[None], mask[None], pos[None], key[None])
        if marginal:
            extra = jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(1, 16))
            other = jax.vmap(lambda k: jnp.tanh(draw(p["head"], "fm", h[0], k)))(extra)
            return jnp.concatenate((z, other), axis=0)
        return readout(arm, h, z, key[None])[0]

    run = runner(policy, public_goal=True, marginal=marginal)
    for split in ("ID", "OOD"):
        tasks = data(SOURCE, split)
        with np.load(SOURCE / "eval-920" / f"{split}-{seed}.npz") as d:
            keys = d["keys"]
        noise = jax.random.split(jax.random.PRNGKey(2026121308), len(keys))
        out = {}
        for retain, label in [(True, "history"), (False, "reset")]:
            _, mask, r, lengths, _ = run(
                tasks,
                keys,
                params["actor"]["params"],
                jnp.zeros((len(keys), 64)),
                (params, jnp.array(retain)),
                noise,
            )
            r, lengths = np.asarray(r), np.asarray(lengths)
            assert np.all(mask[:, ::BLOCKS]) and np.all((lengths >= 1) & (lengths <= 243))
            np.testing.assert_allclose(r, (r > 0) * (1 - 0.9 * lengths / 243), atol=2e-6)
            out[label + "_return"] = r
            out[label + "_length"] = lengths
            print(seed, arm, split, label, r.mean(), (r > 0).mean(), flush=True)
        for field in ("return", "length"):
            np.testing.assert_array_equal(out["history_" + field][:, 0], out["reset_" + field][:, 0])
        tmp = folder / (split + ".tmp.npz")
        np.savez_compressed(tmp, **out, keys=keys, noise=noise, model_sha=sha(path))
        tmp.replace(folder / (split + ".npz"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=TRAIN_ARMS + ("fm_mix16",), required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    evaluate(args.seed, args.arm, args.root)
