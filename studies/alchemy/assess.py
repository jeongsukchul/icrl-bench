"""E11/E12 paired rollouts. All evidence used for a decision precedes that choice."""

import sys
import jax
import jax.numpy as j
import numpy as np

from train import ROOT, METHODS, M, K, D, P, read, bank, net, key, materials, note

MODES = ("ppo", "bc", "fixed5", "resolved", "swap5", "resample", "exchange", "prior", "oracle")
EVAL = 2026122011
REPS = 32
B = 4
LEVELS = (8, 48)
ALT = np.array([0, 2, 1, 3, 5, 4])


def design():
    rng = np.random.default_rng(EVAL)
    seq = np.array(
        [np.r_[np.concatenate([rng.permutation(3) for _ in range(3)]), rng.integers(3)] for _ in range(REPS)],
        np.int32,
    )
    grouped = np.stack([np.concatenate([row[row == x] for x in rng.permutation(3)]) for row in seq])
    assert np.array_equal(np.sort(seq), np.sort(grouped))
    return np.stack((seq, grouped)), rng.integers(1, 48, size=REPS, dtype=np.int32)


@jax.jit
def evaluate(p, bc, d, mem, codes, order, eps, offsets):
    shape = (2, 2, B, 48)
    truth = j.tile(j.arange(48), 4 * B)
    group = j.tile(j.repeat(j.arange(B), 48), 4)
    axis_seq = j.broadcast_to(order[:, None, :, None, :], shape + (K,)).reshape(-1, K)
    initial = j.tile(d["init"][3:, None, :], (2, B, 1)).reshape(-1)
    idx0 = j.broadcast_to(initial, (M, len(initial)))
    size = d["mask"].sum(-1)
    agree = (d["pi"] > 0).sum(-1) == 1
    other = j.asarray(ALT)
    donor = j.arange(len(truth)) - truth + (truth + offsets[group]) % 48
    arm = j.arange(M)[:, None]

    def rollout(mode, reference):
        base = jax.tree.map(lambda a, b: j.where(mode == 1, b, a), p, bc)
        swapped = jax.tree.map(lambda a: a[other], p)

        def step(idx, row):
            k, axis, noise, ref = row
            resolved = agree[idx, axis]
            # For 'resolved', FM starts on unknown colours and hands known colours to G.
            policy_switch = ((mode == 2) & (k >= 5)) | ((mode == 3) & resolved)
            alt_latent = policy_switch | ((mode == 4) & (k >= 5))
            src = j.where(alt_latent, other[:, None], arm)
            ix = j.where(mode == 6, ref[:, donor], j.where(mode == 7, idx0, idx))
            z = mem[src, group + B * (mode == 5), ix, axis]
            oracle = codes[arm // 3, truth, axis]
            z = j.where(mode == 8, oracle[:, :, None, :], z)
            obs = j.concatenate([jax.nn.one_hot(axis, 3), j.full((len(axis), 1), k / K)], -1)

            def infer(w):
                return jax.vmap(net.apply, in_axes=(0, None, 0, None))(
                    w, obs, z, j.ones((len(axis), P), bool)
                )[0]

            logits = j.where(policy_switch[..., None], infer(swapped), infer(base))
            action = (logits + noise[group]).argmax(-1)
            outcome = d["t"][truth, axis, action]
            reward = d["r"][truth, axis, action]
            new = d["nxt"][idx, axis, action, outcome]
            ok = (new >= 0) & d["mask"][new, truth] & (size[new] <= size[idx]) & j.isfinite(logits).all(-1)
            return new, (
                idx,
                j.stack((reward, action, outcome, size[idx], size[new], resolved, ok)).astype(j.int8),
            )

        return jax.lax.scan(step, idx0, (j.arange(K), axis_seq.T, eps, reference))[1]

    ref, raw = rollout(j.array(0), j.zeros((K,) + idx0.shape, dtype=j.int32))
    others = jax.lax.map(lambda mode: rollout(mode, ref)[1], j.arange(1, len(MODES)))
    z = j.concatenate((raw[None], others))
    return z.transpose(2, 0, 3, 4, 1).reshape((7, len(MODES), M) + shape + (K,))


def run(seed):
    assert jax.devices()[0].platform == "gpu"
    folder = ROOT / "out" / str(seed)
    assert (folder / "trained").is_file()
    d = materials()
    codes = j.asarray(np.load(folder / "teacher.npz")["z"])
    p = read(folder / "ppo200.msgpack")
    bc = read(folder / "bc.msgpack")
    q = read(folder / "est.msgpack")
    params = tuple(q[str(i)] for i in range(3))
    a, b, c = jax.random.split(key(EVAL + 12), 3)
    base = jax.random.normal(a, (REPS, P, D))
    fresh = jax.random.normal(b, (REPS, P, D))
    eps = jax.random.gumbel(c, (K, REPS, 6))
    axes, offsets = design()
    chunks = []
    for i in range(0, REPS, B):
        sl = slice(i, i + B)
        mem = bank(params, d["cond"], j.concatenate([base[sl], fresh[sl]]))
        out = np.array(
            evaluate(p, bc, d, mem, codes, j.asarray(axes[:, sl]), eps[:, sl], j.asarray(offsets[sl]))
        )
        assert out[-1].all()
        chunks.append(out[:-1])
        note(seed, "eval", i + B)
    vals = np.concatenate(chunks, axis=5)
    assert vals.shape == (6, len(MODES), M, 2, 2, REPS, 48, K)
    np.testing.assert_array_equal(vals[3, ..., 1:], vals[4, ..., :-1])
    for i in (2, 4):
        np.testing.assert_array_equal(vals[:, i, ..., :5], vals[:, 0, ..., :5])
    for i in (2, 3, 4, 5):
        np.testing.assert_array_equal(vals[:, i, ::3], vals[:, 0, ::3])
    np.testing.assert_array_equal(
        vals[1, 0, :, :, 1, :, :, 0], np.broadcast_to(vals[1, 0, :, :, 1, :, :1, 0], (M, 2, REPS, 48))
    )
    file = folder / "pending.npz"
    np.savez_compressed(
        file,
        **dict(zip(("reward", "action", "outcome", "before", "after", "resolved"), vals)),
        axes=axes,
        methods=METHODS,
        modes=MODES,
        levels=LEVELS,
        offsets=offsets,
        seed=seed,
        eval_seed=EVAL,
    )
    file.replace(folder / "eval.npz")
    note(seed, "complete")


if __name__ == "__main__":
    run(int(sys.argv[1]))
