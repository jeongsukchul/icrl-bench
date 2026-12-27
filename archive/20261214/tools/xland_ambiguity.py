"""Binary hidden-rule diagnostic under an equal prior and a shared reset seed."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import xminigrid as x
from report_xland_teacher import write

from icrl_bench.artifacts import restored
from icrl_bench.envs.xland import ENV, data
from icrl_bench.learners.ppo.xland import ActorCritic, Context


def contrast(lp, lq):
    p, q = jnp.exp(lp), jnp.exp(lq)
    lm = jnp.logaddexp(lp, lq) - jnp.log(2.0)
    js = 0.5 * (p * (lp - lm) + q * (lq - lm)).sum(-1)
    skl = 0.5 * ((p - q) * (lp - lq)).sum(-1)
    tv = 0.5 * jnp.abs(p - q).sum(-1)
    return js, skl, tv, lp.argmax(-1) != lq.argmax(-1)


def rollout(dim, replay=False, goal_only=False):
    env, params = x.make(ENV)
    actor = ActorCritic(dim)

    def one(a, b, reset, key, weights, za, zb, public_weights, public_z):
        pa, pb = params.replace(ruleset=a), params.replace(ruleset=b)
        left, right = env.reset(pa, reset), env.reset(pb, reset)
        same = (left.observation == right.observation).all()

        def step(state, rng):
            left_t, right_t, valid = state

            def logpolicy(z):
                return jax.nn.log_softmax(actor.apply(weights, left_t.observation, z)[0])

            lp, lq = logpolicy(za), logpolicy(zb)
            # Action depends on both hypotheses symmetrically, never on which one is true.
            action = rng if replay else jax.random.categorical(rng, jnp.logaddexp(lp, lq))
            if goal_only:
                public_logits, _ = actor.apply(public_weights, left_t.observation, public_z)
                action = jax.random.categorical(rng, public_logits)
            nl, nr = env.step(pa, left_t, action), env.step(pb, right_t, action)
            differs = (
                (nl.observation != nr.observation).any() | (nl.reward != nr.reward) | (nl.last() != nr.last())
            )
            keep = valid & ~differs & ~nl.last() & ~nr.last()
            return (nl, nr, keep), (valid, valid & differs, *contrast(lp, lq), action)

        _, outs = jax.lax.scan(
            step, (left, right, same), key if replay else jax.random.split(key, params.max_steps)
        )
        return same, outs

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, None, 0, 0, None, 0)))


def run(root, dim, reference=None, seeds=(42, 43, 44), goal_only=False):
    envs = data(root, "paired")
    if reference and goal_only:
        raise ValueError("choose one behavior")
    out = root / ("public_probe" if goal_only else "matched" if reference else "ambiguity")
    out.mkdir(exist_ok=True)
    probe = rollout(dim, reference is not None, goal_only)
    rows = []
    for seed in seeds:
        weights = restored(root / "teacher" / str(seed) / "policy-920.msgpack")["params"]
        z = Context(dim).apply({"params": weights["context"]}, envs.goal, envs.rules)
        public_weights, public_z = weights, z
        if goal_only:
            public_weights = restored(root / "goal" / str(seed) / "policy-920.msgpack")["params"]
            public_z = Context(dim).apply(
                {"params": public_weights["context"]}, envs.goal, jnp.zeros_like(envs.rules)
            )
            np.testing.assert_array_equal(public_z[::2], public_z[1::2])
        if reference:
            with np.load(reference / "ambiguity" / f"prefix-{seed}.npz") as f:
                keys, tape, mask, events = (f[k] for k in ("keys", "actions", "active", "reveal"))
            assert (reference / "paired.npz").read_bytes() == (root / "paired.npz").read_bytes()
        else:
            with np.load(root / "eval-920" / f"paired-{seed}.npz") as f:
                keys = f["keys"][::2]
        n, k = keys.shape[:2]
        blocks = []
        for j in range(k):
            ok, results = probe(
                jax.tree.map(lambda a: a[::2], envs),
                jax.tree.map(lambda a: a[1::2], envs),
                keys[:, j, 0],
                tape[:, j] if reference else keys[:, j, 1],
                {"params": weights["actor_critic"]},
                z[::2],
                z[1::2],
                {"params": public_weights["actor_critic"]},
                public_z[::2],
            )
            assert np.asarray(ok).all()
            blocks.append(jax.tree.map(np.asarray, results))
        active, reveal, js, skl, tv, disagree, actions = map(lambda t: np.stack(t, axis=1), zip(*blocks))
        assert np.all(reveal.sum(-1) <= 1) and np.all(active[:, :, 0])
        if reference:
            np.testing.assert_array_equal(active, mask)
            np.testing.assert_array_equal(reveal, events)
        # Equal binary posterior until public evidence rules out one hypothesis.
        found = reveal.any(-1)
        entropy = 1 - np.maximum.accumulate(found, axis=1).astype(int)
        gap = np.linalg.norm(np.asarray(z[::2] - z[1::2]), axis=-1)
        # W2 of two equiprobable atoms vs their moment-matched rank-one Gaussian.
        w2 = gap / 2 * np.sqrt(2 - 2 * np.sqrt(2 / np.pi))
        np.savez_compressed(
            out / f"prefix-{seed}.npz",
            active=active,
            reveal=reveal,
            js=js,
            symmetric_kl=skl,
            tv=tv,
            disagree=disagree,
            actions=actions,
            entropy=entropy,
            keys=keys,
            w2=w2,
            latent_gap=gap,
        )
        for j in range(k):
            a = active[:, j]
            rows.append(
                dict(
                    seed=seed,
                    k=j + 1,
                    ambiguous_steps=int(a.sum()),
                    entropy_bits=entropy[:, j].mean(),
                    reveal_probability=found[:, j].mean(),
                    mean_js=js[:, j][a].mean(),
                    mean_symmetric_kl=skl[:, j][a].mean(),
                    mean_tv=tv[:, j][a].mean(),
                    argmax_disagreement=disagree[:, j][a].mean(),
                    any_tv_over_half=((tv[:, j] > 0.5) & a).any(-1).mean(),
                    posterior_w2_after_k=(w2 * entropy[:, j]).mean(),
                )
            )
        print(
            seed,
            "reveal",
            found.mean(),
            "entropy",
            entropy.mean(0)[[0, 4, 9, 19]],
            "js",
            js[active].mean(),
            "skl",
            skl[active].mean(),
            "tv",
            tv[active].mean(),
            "different",
            disagree[active].mean(),
            "any_tv>.5",
            ((tv > 0.5) & active).any(-1).mean(),
            "w2prior",
            w2.mean(),
            flush=True,
        )
    write(out / ("episodes.csv" if len(seeds) == 3 else f"episodes-{seeds[0]}.csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/xland_teacher"))
    parser.add_argument("--dim", type=int, choices=[0, 32, 64], default=0)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--goal-only", action="store_true")
    args = parser.parse_args()
    run(
        args.root,
        args.dim,
        args.reference,
        [args.seed] if args.seed is not None else [42, 43, 44],
        args.goal_only,
    )
