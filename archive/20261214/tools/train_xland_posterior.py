"""Matched supervised posterior training from public exploration and frozen teacher codes."""

import argparse
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import from_bytes, to_bytes
from xland_trials import DEST, SOURCE

from icrl_bench.artifacts import atomic, durable_bytes, log, sha
from icrl_bench.imitation.xland_posterior import METHODS, History, draw, init, loss

STEPS = 3000
BATCH = 128


def read(paths):
    parts = []
    for p in paths:
        with np.load(p) as f:
            parts.append(tuple(f[k] for k in ("tokens", "mask", "target", "length", "index")))
    x, m, y, lengths, idx = map(np.concatenate, zip(*parts))
    assert len(set(idx)) == len(idx)
    return (jax.device_put(x), jax.device_put(m), jax.device_put(y)), int(lengths.sum())


def fit(folder, seed, method, train, valid, config):
    dest = folder / method
    dest.mkdir(exist_ok=True)
    config = dict(config, method=method)
    import json

    if (dest / "config.json").exists() and config != json.loads((dest / "config.json").read_text()):
        raise ValueError("config mismatch")
    atomic(dest / "config.json", config)
    x, m, y = train
    mean, std = y.mean(0), jnp.maximum(y.std(0), 0.01)
    norm = (y - mean) / std
    params = init(jax.random.PRNGKey(seed), method, x[:1].astype(float), m[:1])
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(0.0, 3e-4, 100, STEPS, 3e-5)),
    )
    state = opt.init(params)

    def update(carry, i, dataset):
        x, m, norm = dataset
        p, s = carry
        a, b = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed + 991), i))
        idx = jax.random.randint(a, (BATCH,), 0, len(x))
        v, g = jax.value_and_grad(loss)(p, method, x[idx].astype(float), m[idx], norm[idx], b)
        delta, s = opt.update(g, s, p)
        return (optax.apply_updates(p, delta), s), v

    @jax.jit
    def block(p, s, i, dataset):
        return jax.lax.scan(lambda carry, j: update(carry, j, dataset), (p, s), i + jnp.arange(100))

    @jax.jit
    def validate(p, valid):
        a, b, c = valid
        h = History().apply(p[0], a.astype(float), b)
        sample = jnp.clip(mean + std * draw(p[1], method, h, jax.random.PRNGKey(9517)), -1, 1)
        err = ((sample - c[:, None]) ** 2).mean(-1)
        return (err * b).sum() / b.sum(), err[:, 0].mean(), err[:, -3].mean()

    start = 0
    ck = dest / "learner.msgpack"
    if ck.exists():
        params, state, start = from_bytes((params, state, start), ck.read_bytes())
        params, state = jax.device_put((params, state))
    begin = monotonic()
    for i in range(start, STEPS, 100):
        (params, state), metrics = block(params, state, i, (x, m, norm))
        val, first, last = map(float, validate(params, valid))
        if not np.isfinite(np.asarray(metrics)).all() or not np.isfinite(val):
            raise FloatingPointError(method)
        log(
            dest,
            dict(
                seed=seed,
                method=method,
                update=i + 100,
                loss=float(metrics.mean()),
                valid_sample_mse=val,
                first=first,
                last=last,
                seconds=round(monotonic() - begin, 1),
            ),
        )
        if (i + 100) % 500 == 0:
            durable_bytes(ck, to_bytes((params, state, i + 100)))
    durable_bytes(dest / "model.msgpack", to_bytes((params, mean, std)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    seed = args.seed
    folder = DEST / str(seed)
    paths = sorted(folder.glob("train-*.npz"))
    train, n = read(paths)
    valid, _ = read([folder / "valid-00000.npz"])
    assert n >= 30_000_000
    config = dict(
        seed=seed,
        updates=STEPS,
        batch=BATCH,
        teacher=sha(SOURCE / "teacher" / str(seed) / "policy-920.msgpack"),
        train_steps=n,
        training_data=[sha(p) for p in paths],
        nfe=32,
        latent_dim=64,
        chunk=81,
        K=20,
    )
    for method in METHODS:
        fit(folder, seed, method, train, valid, config)


if __name__ == "__main__":
    main()
