"""The suite's online trainer (parity_run.train, online branch) with knobs, for diagnosing the estimator.
Knobs come from the arm name, e.g. "PointZ@u4,d1": u = update multiplier (4000 * u), b = tasks-per-stage multiplier
(more histories and labels), d = 1 adds the estimator loss on a random shorter prefix of the same histories,
w = weight of the estimator loss, l = learning-rate multiplier. With no knobs it follows the suite's trainer."""
import hashlib
import time

import jax
import jax.numpy as j
import numpy as np
import optax
from parity_spec import TASK, REACH, check, note, write
from parity_run import reacher_times
from prefix_model import Memory, encode
from prefix_run import archive, compact, save_model, load_model
from prefix_world import key


def knobs(arm):
    out = dict(u=1., b=1., d=0., w=1., l=1., a=0.)
    if "@" in arm:
        for part in arm.split("@", 1)[1].split(","):
            assert part[0] in out, part
            out[part[0]] = float(part[1:])
    return out


def train(g, i, s, ag, order, kn):
    folder, protocol = order.folder, order.protocol
    path = folder / "ASTEROID.msgpack"
    if path.with_suffix(".json").exists():
        return load_model(path, protocol)
    tic = time.monotonic()
    _, n, k, h, b, t, _ = TASK[i]
    b = min(int(round(b * kn["b"])), g.ntrain)
    total = int(round(4000 * kn["u"]))
    L = k * h
    roll = g.make_roll(ag, True)
    targets = g.target()
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adamw(.001 * kn["l"]))
    print("own_train", dict(kn), "tasks/stage", b, "ntrain", g.ntrain, "updates", total, flush=True)

    def loss(p, pool, idx, rng):
        x, q, y, z, times = pool
        mask = j.arange(L)[None] < times[idx, None]
        mem = encode(p["polmem"], x[idx // t])
        act, _ = ag.logits(p, mem, mask, q[idx], rng)
        supervised = (j.square(act - y[idx]).mean() if ag.policy.continuous else
                      optax.softmax_cross_entropy_with_integer_labels(act, y[idx]).mean())
        est = ag.est.apply(p["est"], mem, mask, rng, target=z[idx // t]) if ag.est else j.float32(0)
        if ag.est and kn["d"]:
            a, c = jax.random.split(jax.random.fold_in(rng, 7))
            short = j.floor(jax.random.uniform(a, times[idx].shape) * (times[idx] + 1)).astype(j.int32)
            est = .5 * (est + ag.est.apply(p["est"], mem, j.arange(L)[None] < short[:, None], c, target=z[idx // t]))
        if hasattr(ag, "event_loss"):
            extra = ag.event_loss(p, mem, mask, x[idx // t])
            return supervised + kn["w"] * est + extra, j.stack([supervised, est, extra])
        return supervised + kn["w"] * est, j.stack([supervised, est])

    @jax.jit
    def update(par, st, pool, idx, offset):
        def one(c, args):
            p, state = c
            (v, aux), grad = jax.value_and_grad(loss, has_aux=True)(p, pool, args[0], key(s, args[1] + 30000))
            changes, state = opt.update(grad, state, p)
            return (optax.apply_updates(p, changes), state), j.r_[v, aux]
        return jax.lax.scan(one, (par, st), (idx, j.arange(len(idx)) + offset))

    rows, offset, source, noops = [], 0, 0, 0

    def initialize(x, q):
        enc = Memory().init(key(s, 71), j.zeros((1, 1, x.shape[-1])))
        mem, mask = j.zeros((1, 1, 32)), j.ones((1, 1), bool)
        z = j.zeros((1, 1, g.d)) if ag.est and not ag.aux else j.zeros((1, 0, 1))
        p = dict(polmem=enc, policy=ag.policy.init(key(s, 72), mem, mask, j.zeros((1, q.shape[-1])), z))
        if ag.est:
            p["est"] = ag.est.init(key(s, 52), mem, mask, key(s, 53), target=j.zeros((1, g.d)))
        return p

    schema = g.schema if hasattr(g, "schema") else archive(g)[:2]
    par = initialize(*schema)
    for stage in range(k):
        order.check()
        check(i)
        rng = np.random.default_rng([s, 177, stage])
        ids = rng.permutation(g.ntrain)[:b]
        f = (np.arange(t)[None] + rng.random((b, t))) / t
        gather = roll(par, "train", ids, stage + 1, 0, s * 10000 + stage)
        x, q, y, _, start, end = compact(gather, targets[ids], h, stage + 1)
        source += int(end.sum())
        assert ((end - start) >= t).all(), (stage, min(end - start), t)
        offsets = (f * (end - start)[:, None]).astype("i")
        if i in REACH or i == 194:
            assert np.all(end - start == h)
            offsets = reacher_times(offsets, h)
        chosen = start[:, None] + offsets
        assert (np.diff(chosen, axis=-1) > 0).all()
        row = np.arange(b)[:, None]
        sel = lambda a: a[row, chosen].reshape(b * t, *a.shape[2:])
        piece = [x, sel(q), sel(y), targets[ids], chosen.reshape(-1).astype("i")]
        if i == 177:
            noops += int(np.sum(piece[2] == 0))
        if stage == 0:
            st = opt.init(par)
            pool = [j.zeros((b * k, L, piece[0].shape[-1]), j.float32)]
            pool.extend(j.zeros((len(a) * k, *a.shape[1:]), a.dtype) for a in piece[1:])
        pool[0] = pool[0].at[b * stage:b * (stage + 1), :piece[0].shape[1]].set(piece[0])
        for u, a in enumerate(piece[1:], 1):
            pool[u] = pool[u].at[stage * len(a):(stage + 1) * len(a)].set(a)
        count = (stage + 1) * b * t
        steps = total * (stage + 1) // k - offset
        extra_n = 64 * steps - b * t
        idx = np.r_[rng.permutation(b * t) + stage * b * t, rng.integers(count, size=extra_n)] if extra_n >= 0 else \
            rng.permutation(b * t)[:64 * steps] + stage * b * t
        rng.shuffle(idx)
        (par, st), v = update(par, st, pool, j.asarray(idx.reshape(steps, 64), "i"), j.int32(offset))
        val, behavior, est, *extra = map(float, v.mean(0))
        assert np.isfinite(val)
        offset += steps
        rows.append({"train/updates": offset, "train/loss": val, "train/action_loss": behavior, "train/context_loss": est,
                     "train/labels": count, "train/fresh_steps": source, "train/seconds": time.monotonic() - tic})
        write(path.with_suffix(".progress"), rows=rows)
        note(i, "own", s, stage, offset, val, round(est, 5), round(time.monotonic() - tic, 2))
    assert offset == total
    save_model(path, par, rows, protocol)
    return par
