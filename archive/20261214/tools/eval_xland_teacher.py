"""Paired policy intervention, K independent resets per fixed task without policy memory."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import xminigrid as x

from icrl_bench.artifacts import atomic, restored, sha
from icrl_bench.envs.xland import ENV, data
from icrl_bench.learners.ppo.xland import ActorCritic, Context


def evaluator(latent_dim=0):
    env, p = x.make(ENV)

    def one(rs, reset, actions, params, z, other):
        args = p.replace(ruleset=rs)
        start = env.reset(args, reset)

        def step(carry, key):
            t, alive = carry
            net = ActorCritic(latent_dim)
            logits, _ = net.apply(params, t.observation, z)
            alt, _ = net.apply(params, t.observation, other)
            kl = jnp.sum(jax.nn.softmax(logits) * (jax.nn.log_softmax(logits) - jax.nn.log_softmax(alt)))
            a = jax.random.categorical(key, logits)
            nxt = env.step(args, t, a)
            return (nxt, alive & ~nxt.last()), (nxt.reward * alive, alive, kl * alive)

        _, (reward, active, kl) = jax.lax.scan(
            step, (start, jnp.bool_(True)), jax.random.split(actions, p.max_steps)
        )
        return reward.sum(), active.sum(), kl.sum() / active.sum()

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, None, 0, 0)))


def evaluate(root, seeds, evaluation_seed, k, update, wait=False):
    out = root / f"eval-{update}"
    out.mkdir(exist_ok=True)
    fn = None
    for seed in seeds:
        if wait:
            import time

            deadline = time.monotonic() + 900
            for name in ("teacher", "goal"):
                path = root / name / str(seed) / f"policy-{update}.msgpack"
                while not path.is_file():
                    if time.monotonic() > deadline:
                        raise TimeoutError(path)
                    time.sleep(2)
        dims = {
            json.loads((root / name / str(seed) / "config.json").read_text()).get("latent_dim", 0)
            for name in ("teacher", "goal")
        }
        if len(dims) != 1:
            raise ValueError("mismatched dimensions")
        if fn is None:
            latent_dim = dims.pop()
            fn = evaluator(latent_dim)
        elif dims != {latent_dim}:
            raise ValueError("inconsistent seeds")
        models = {
            name: restored(root / name / str(seed) / f"policy-{update}.msgpack")["params"]
            for name in ("teacher", "goal")
        }
        for j, split in enumerate(("ID", "OOD", "paired")):
            tasks = data(root, split)
            n = len(tasks.goal)
            paired = split == "paired"
            rng = np.random.default_rng([evaluation_seed, j])
            keys = rng.integers(0, 2**32, (n // 2 if paired else n, k, 2, 2), dtype=np.uint32)
            if paired:
                keys = keys.repeat(2, axis=0)
            ids = jnp.repeat(jnp.arange(n), k)
            worlds = jax.tree.map(lambda t: t[ids], tasks)

            def encode(name, rules):
                return Context(latent_dim).apply({"params": models[name]["context"]}, tasks.goal, rules)

            blank = jnp.zeros_like(tasks.rules)
            latent = {
                "teacher": encode("teacher", tasks.rules),
                "goal": encode("goal", blank),
                "masked": encode("teacher", blank),
            }
            if paired:
                latent["swapped"] = latent["teacher"][jnp.arange(n) ^ 1]
            # Inference interventions on the same checkpoint. Hybrid codes are diagnostic only.
            if not latent_dim:
                latent["learned_only"] = latent["teacher"].at[:, 1:9].set(0.0)
                latent["slots_only"] = latent["masked"].at[:, 1:9].set(latent["teacher"][:, 1:9])
            arrays = {}
            for arm, z in latent.items():
                actor = models["goal" if arm == "goal" else "teacher"]["actor_critic"]
                other = latent["swapped" if paired else "masked"] if arm == "teacher" else z
                ret, length, kl = fn(
                    worlds,
                    keys[:, :, 0].reshape(-1, 2),
                    keys[:, :, 1].reshape(-1, 2),
                    {"params": actor},
                    z[ids],
                    other[ids],
                )
                ret, length, kl = [np.asarray(a).reshape(n, k) for a in (ret, length, kl)]
                if not (
                    np.isfinite(ret).all()
                    and np.isfinite(kl).all()
                    and ((length >= 1) & (length <= 243)).all()
                ):
                    raise ValueError("invalid evaluation")
                np.testing.assert_allclose(ret, (ret > 0) * (1 - 0.9 * length / 243), atol=2e-6)
                print(
                    seed,
                    split,
                    arm,
                    round(ret.mean(), 4),
                    round((ret > 0).mean(), 4),
                    round(kl.mean(), 4),
                    flush=True,
                )
                arrays[arm + "_return"] = ret
                arrays[arm + "_length"] = length
                arrays[arm + "_code"] = np.asarray(z)
                if arm == "teacher":
                    arrays["kl"] = kl
            np.savez_compressed(out / f"{split}-{seed}.npz", **arrays, keys=keys)
    atomic(
        out / "config.json",
        dict(
            seeds=seeds,
            evaluation_seed=evaluation_seed,
            latent_dim=latent_dim,
            K=k,
            horizon=243,
            history_retained=False,
            update=update,
            policies={
                f"{arm}-{seed}": sha(root / arm / str(seed) / f"policy-{update}.msgpack")
                for seed in seeds
                for arm in ["teacher", "goal"]
            },
            splits={s: sha(root / (s + ".npz")) for s in ["ID", "OOD", "paired"]},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/xland_teacher"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--eval-seed", type=int, default=2026121306)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--update", type=int, default=920)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    evaluate(args.root, args.seeds, args.eval_seed, args.episodes, args.update, args.wait)
