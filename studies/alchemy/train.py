"""E11. Matched full-map and current-axis labels on the P9 Symbolic Alchemy control."""

from pathlib import Path
import os
import sys
import json
import jax
import jax.numpy as j
import numpy as np
import optax
from flax import linen as nn
from estimate import (
    D,
    P,
    NF,
    SETS,
    HEADS,
    data,
    conditioning,
    pools,
    indices,
    gaussian_nll,
    key,
    note,
    dump,
    read,
)
from student import net, update, txbc, txppo, K, LANES, MB, BC, BLOCK, UPDATES
from rl import gather

ROOT = Path(os.environ["ROOT"])
METHODS = ("full_point", "full_gaussian", "full_fm", "axis_point", "axis_gaussian", "axis_fm")
M = len(METHODS)


def repeat(x):
    return jax.tree.map(lambda v: j.broadcast_to(v, (M,) + v.shape), x)


class Teacher(nn.Module):
    @nn.compact
    def __call__(self, x):
        z = nn.tanh(nn.Dense(D)(nn.silu(nn.Dense(64)(x[:, :9]))))
        return z, nn.Dense(18)(z).reshape(-1, 3, 6)[j.arange(len(x)), j.argmax(x[:, 9:], axis=-1)]


def teacher(seed, d, root):
    # Column j is the signed colour-pair vector for deficient axis j.
    axis = j.broadcast_to(j.eye(3), (48, 3, 3))
    phys = j.broadcast_to(d["physics"][:, None].reshape(48, 1, 3, 3), (48, 3, 3, 3))
    state = j.stack([phys, phys * axis[:, :, None, :]])
    inputs = j.concatenate(
        [state.reshape(2, 144, 9), j.broadcast_to(axis.reshape(1, 144, 3), (2, 144, 3))], -1
    )
    labels = d["r"].argmax(-1).reshape(144)
    assert np.unique(np.array(inputs[1]), axis=0).shape[0] == 18
    column = (phys * axis[:, :, None, :]).sum(-1)
    np.testing.assert_array_equal(
        np.asarray(2 * j.abs(column).argmax(-1) + (column.sum(-1) > 0)), labels.reshape(48, 3)
    )
    model = Teacher()
    tx = optax.adam(0.004)

    def solve(x):
        p = model.init(key(12384 + seed), x)

        def loss(a):
            return optax.softmax_cross_entropy_with_integer_labels(model.apply(a, x)[1], labels).mean()

        def step(c, _):
            p, s = c
            l, g = jax.value_and_grad(loss)(p)
            u, s = tx.update(g, s, p)
            return (optax.apply_updates(p, u), s), l

        (p, _), ls = jax.lax.scan(step, (p, tx.init(p)), None, length=1500)
        y, a = model.apply(p, x)
        return p, (y - y.mean(0)) / y.std(0), a, ls

    params, z, logits, l = jax.jit(jax.vmap(solve))(inputs)
    assert bool(j.isfinite(z).all() & (logits.argmax(-1) == labels[None]).all())
    z = z.reshape(2, 48, 3, D)
    codes = np.array(z)
    assert np.allclose(codes[0], codes[0, :, :1])
    distinct = [[len(np.unique(np.round(m[:, ax], 4), axis=0)) for ax in range(3)] for m in codes]
    assert distinct == [[48, 48, 48], [6, 6, 6]], distinct
    dump(root / "teacher.msgpack", params)
    np.savez(root / "teacher.npz", z=z, logits=logits, loss=l, labels=labels)
    note("both teachers verified 144/144", np.asarray(l[:, -1]))
    return z


def materials():
    d = data()
    d["cdf"] = pools(d)
    mask = d["mask"]
    # Identical exact expert supervision. Only the latent target differs.
    d["pi"] = j.einsum("ht,tac->hac", mask / mask.sum(1, keepdims=True), jax.nn.one_hot(d["r"].argmax(-1), 6))
    n = len(mask)
    d["cond"] = j.concatenate(
        [j.broadcast_to(conditioning(d)[:, None, :], (n, 3, 48)), j.broadcast_to(j.eye(3), (n, 3, 3))], -1
    )
    return d


def fit(seed, d, z, root):
    point, gauss, flow = HEADS[:3]
    tx = optax.chain(optax.clip_by_global_norm(2.0), optax.adam(0.0005))

    def solve(y):
        ex = d["cond"][0, 0]
        a, b, c = jax.random.split(key(seed), 3)
        init = (point.init(a, ex), gauss.init(b, ex), flow.init(c, j.zeros(D), j.zeros(1), ex))

        def step(carry, i):
            p, s = carry
            a, b, c, e, f = jax.random.split(jax.random.fold_in(key(seed + 5723), i), 5)
            ix = indices(a, d["cdf"], 256)
            ax = jax.random.randint(b, (256,), 0, 3)
            tr = jax.random.categorical(c, j.where(d["mask"][ix], 0.0, -j.inf))
            x = d["cond"][ix, ax]
            target = y[tr, ax]
            noise = jax.random.normal(e, (256, D))
            t = jax.random.uniform(f, (256, 1))

            def loss(q):
                v = flow.apply(q[2], (1 - t) * noise + t * target, t, x)
                vals = j.stack(
                    [
                        j.square(point.apply(q[0], x) - target).mean(),
                        gaussian_nll(target, *gauss.apply(q[1], x)).mean(),
                        j.square(v - (target - noise)).mean(),
                    ]
                )
                return vals.sum(), vals

            (_, v), g = jax.value_and_grad(loss, has_aux=True)(p)
            u, w = zip(*(tx.update(a, b, c) for a, b, c in zip(g, s, p)))
            return (optax.apply_updates(p, u), w), v

        (p, _), ls = jax.lax.scan(step, (init, tuple(tx.init(q) for q in init)), j.arange(4000))
        return p, ls

    params, ls = jax.jit(jax.vmap(solve))(z)
    assert np.isfinite(ls).all()
    dump(root / "est.msgpack", params)
    np.save(root / "loss.npy", ls)
    note("estimator update 4000", np.asarray(ls[:, -100:].mean(1)))
    return params


@jax.jit
def bank(params, cond, noise):
    point, gauss, flow = HEADS[:3]

    def one_teacher(p):
        def generate(n):
            eps = j.broadcast_to(n, cond.shape[:2] + (P, D))
            pt = j.broadcast_to(point.apply(p[0], cond)[:, :, None, :], eps.shape)
            mu, sd = gauss.apply(p[1], cond)
            g = mu[:, :, None, :] + sd[:, :, None, :] * eps
            x = j.broadcast_to(cond[:, :, None, :], eps.shape[:-1] + (51,))

            def body(t, z):
                return z + flow.apply(p[2], z, t / NF, x) / NF

            fm = jax.lax.fori_loop(0, NF, body, eps)
            return j.stack((pt, g, fm))

        return jax.lax.map(generate, noise).swapaxes(0, 1)

    return jax.lax.map(one_teacher, params).reshape((M, len(noise), len(cond), 3, P, D))


def apply(p, d, mem, obs):
    ix, group, axis, age = obs
    x = j.concatenate((jax.nn.one_hot(axis, 3), age[..., None] / K), -1)
    z = mem[j.arange(M)[:, None], group, ix, axis]
    return jax.vmap(net.apply)(p, x, z, j.ones(z.shape[:-1], bool))


def init(seed):
    return repeat(net.init(key(seed + 1771), j.zeros((1, 4)), j.zeros((1, P, D)), j.ones((1, P), bool)))


# P9 behavior cloning and PPO update equations, with a new input lookup above.
def bc_loss(p, d, mem, rng, val):
    a, b, c, e = jax.random.split(rng, 4)
    n = 1024 if val else 256
    idx = indices(a, d["cdf"], n)
    axis = jax.random.randint(b, (n,), 0, 3)
    time = jax.random.randint(c, (n,), 0, K)
    group = jax.random.randint(e, (n,), SETS - 2 if val else 0, SETS if val else SETS - 2)
    obs = repeat((idx, group, axis, time))
    logits = apply(p, d, mem, obs)[0]
    teacher = d["pi"][idx, axis]
    kl = ((j.log(teacher[None] + 1e-10) - jax.nn.log_softmax(logits)) * teacher[None]).sum(-1).mean(-1)
    return kl.sum(), kl


@jax.jit
def bc_chunk(p, s, d, mem, keys):
    def step(state, k):
        p, s = state
        (_, v), g = jax.value_and_grad(bc_loss, has_aux=True)(p, d, mem, k, False)
        return update(p, s, g, txbc), v

    (p, s), loss = jax.lax.scan(step, (p, s), keys)
    _, valid = bc_loss(p, d, mem, key(451207), True)
    return p, s, loss.mean(0), valid


def clone(seed, d, mem, root):
    p = init(seed)
    s = jax.vmap(txbc.init)(p)
    best = j.full((M,), j.inf)
    bestp = p
    log = []
    for i in range(BLOCK, BC + 1, BLOCK):
        keys = jax.random.split(key(seed * 540 + i), BLOCK)
        p, s, tr, vl = bc_chunk(p, s, d, mem, keys)
        assert np.isfinite(vl).all()
        bestp = jax.tree.map(
            lambda a, b: j.where((vl < best).reshape((M,) + (1,) * (a.ndim - 1)), a, b), p, bestp
        )
        best = j.minimum(best, vl)
        log.append(dict(i=i, train=tr.tolist(), val=vl.tolist()))
        note("BC", seed, i, np.round(vl, 4))
        (root / "bc.json").write_text(json.dumps(log))
    dump(root / "bc_final.msgpack", p)
    dump(root / "bc.msgpack", bestp)
    return bestp


def episode(p, d, mem, truth, initial, group, axes, gumbel, carry):
    size = d["mask"].astype(j.int32).sum(-1)
    before = repeat(initial)

    def step(idx, x):
        k, axis, eps = x
        obs = (idx, repeat(group), repeat(axis), repeat(j.full_like(axis, k)))
        logits, val, _ = apply(p, d, mem, obs)
        a = (logits + eps[None]).argmax(-1).astype(j.int32)
        lp = gather(jax.nn.log_softmax(logits), a)
        outcome = d["t"][truth[None], axis[None], a]
        r = d["r"][truth[None], axis[None], a]
        new = d["nxt"][idx, axis[None], a, outcome]
        ok = (new >= 0) & d["mask"][new, truth[None]] & (size[new] <= size[idx])
        return j.where(carry, new, before), (obs, a, lp, val, outcome, r, ok, size[idx], size[new])

    return jax.lax.scan(step, before, (j.arange(K), axes.T, gumbel))[1]


@jax.jit
def collect(p, d, mem, rng):
    g, a, t, v, s, e = jax.random.split(rng, 6)
    group = jax.random.randint(g, (LANES,), 0, SETS - 2)
    order = jax.random.uniform(a, (LANES, 3, 3)).argsort(axis=-1).reshape(LANES, 9)
    axes = j.concatenate([order, jax.random.randint(e, (LANES, 1), 0, 3)], axis=-1)
    truth = jax.random.randint(t, (LANES,), 0, 48)
    init = d["init"][jax.random.randint(v, (LANES,), 0, 5), truth]
    eps = jax.random.gumbel(s, (K, LANES, 6))
    ob, act, lp, val, outcome, r, ok, _, _ = episode(p, d, mem, truth, init, group, axes, eps, True)

    def gae(a, x):
        y, w, z = x
        a = z / 15.0 - y + w + 0.95 * a
        return a, a

    _, adv = jax.lax.scan(
        gae, j.zeros_like(val[0]), (val, j.concatenate([val[1:], j.zeros_like(val[:1])]), r), reverse=True
    )
    ret = val + adv
    adv = (adv - adv.mean((0, 2), keepdims=True)) / (adv.std((0, 2), keepdims=True) + 1.0e-7)
    pack = jax.tree.map(lambda t: t.swapaxes(0, 1).reshape(M, -1), (ob, act, lp, val, outcome, adv, ret))
    return pack, r.sum(0).mean(-1), ok.all()


def objective(p, d, mem, rows):
    obs, act, lp, old_v, outcome, adv, ret = rows
    logits, val, pred = apply(p, d, mem, obs)
    l = jax.nn.log_softmax(logits)
    diff = gather(l, act) - lp
    ratio = j.exp(diff)
    pg = -j.minimum(ratio * adv, j.clip(ratio, 0.8, 1.2) * adv).mean(-1)
    vf = 0.5 * j.maximum((val - ret) ** 2, (old_v + j.clip(val - old_v, -0.2, 0.2) - ret) ** 2).mean(-1)
    selected = j.take_along_axis(pred, act[..., None, None], axis=-2).squeeze(-2)
    aux = optax.softmax_cross_entropy_with_integer_labels(selected, outcome).mean(-1)
    ent = -(j.exp(l) * l).sum(-1).mean(-1)
    kl = (ratio - 1.0 - diff).mean(-1)
    return (pg + 0.5 * vf + 0.1 * aux - 0.001 * ent).sum(), j.stack((pg, vf, aux, ent, kl), -1)


@jax.jit
def optimize(p, s, d, mem, rows, rng):
    def minibatch(state, index):
        q, w = state
        batch = jax.tree.map(lambda x: x[:, index], rows)
        (_, metrics), grad = jax.value_and_grad(objective, has_aux=True)(q, d, mem, batch)
        return update(q, w, grad, txppo), metrics

    keys = jax.random.split(rng, 4)
    order = jax.vmap(lambda k: jax.random.permutation(k, K * LANES))(keys)
    (p, s), v = jax.lax.scan(minibatch, (p, s), order.reshape(-1, MB))
    return p, s, v.mean(0)


def trainrl(seed, d, mem, root):
    p = read(root / "bc.msgpack")
    s = jax.vmap(txppo.init)(p)
    with (root / "train.jsonl").open("w") as f:
        for i in range(1, UPDATES + 1):
            a, b = jax.random.split(jax.random.fold_in(key(64135 + seed), i))
            batch, r, ok = collect(p, d, mem, a)
            p, s, stats = optimize(p, s, d, mem, batch, b)
            assert bool(ok) and np.isfinite(stats).all()
            print(
                json.dumps(dict(i=i, decisions=i * K * LANES, r=r.tolist(), loss=stats.tolist())),
                file=f,
                flush=True,
            )
            if i == 1 or i % 10 == 0:
                note(seed, "PPO", i, "return", np.round(r, 2))
            if i in [50, 100, 200]:
                dump(root / f"ppo{i}.msgpack", p)


def run(seed):
    assert jax.devices()[0].platform == "gpu"
    root = ROOT / "out" / str(seed)
    root.mkdir(exist_ok=False)
    d = materials()
    z = teacher(seed, d, root)
    params = fit(seed, d, z, root)
    mem = bank(params, d["cond"], jax.random.normal(key(seed + 8187), (SETS, P, D)))
    assert bool(j.isfinite(mem).all())
    note(seed, "buffer", mem.shape)
    clone(seed, d, mem, root)
    trainrl(seed, d, mem, root)
    (root / "trained").touch()


if __name__ == "__main__":
    run(int(sys.argv[1]))
