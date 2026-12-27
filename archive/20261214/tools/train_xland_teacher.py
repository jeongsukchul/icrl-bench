"""Train a privileged XLand teacher or an independently optimized goal-only policy."""

import argparse
import json
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
import optax
import xminigrid as x
from flax.serialization import from_bytes, to_bytes

from icrl_bench.artifacts import atomic, durable_bytes, sha
from icrl_bench.envs.xland import ENV, data
from icrl_bench.learners.ppo.xland import Policy, advantages, logp, loss


def train(args):
    root = args.root
    dest = root / args.arm / str(args.seed)
    dest.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        vars(args), root=str(root), env=ENV, train_hash=sha(root / "train.npz"), xminigrid=x.__version__
    )
    if not args.latent_dim:
        cfg.pop("latent_dim")
    if (dest / "config.json").exists():
        if json.loads((dest / "config.json").read_text()) != cfg:
            raise ValueError("config mismatch")
    else:
        atomic(dest / "config.json", cfg)
    env, p = x.make(ENV)
    n = args.worlds
    size = n * args.rollout
    assert size % args.batch == 0
    tasks = data(root, "train")

    def reset(key):
        keys = jax.random.split(key, n)

        def one(k):
            k1, k2, k3 = jax.random.split(k, 3)
            idx = jax.random.randint(k1, (), 0, len(tasks.goal))
            rs = jax.tree.map(lambda t: t[idx], tasks)
            state = env.reset(p.replace(ruleset=rs), k2)
            visible = (args.arm == "teacher") & (jax.random.uniform(k3) >= args.dropout)
            return state, jnp.where(visible, rs.rules, 0)

        return jax.vmap(one)(keys)

    def inputs(s):
        state, r = s
        return state.observation, state.state.goal_encoding, r

    key, init, reset_key = jax.random.split(jax.random.PRNGKey(args.seed), 3)
    state = jax.jit(reset)(reset_key)
    params = Policy(args.latent_dim).init(init, *inputs(state))
    schedule = optax.linear_schedule(4e-4, 4e-5, args.updates * args.epochs * (size // args.batch))
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(schedule, eps=1e-5))
    optimizer = opt.init(params)

    def update(carry, _):
        params, optimizer, state, key = carry

        def simulate(carry, _):
            s, key = carry
            key, ka, kr = jax.random.split(key, 3)
            obs = inputs(s)
            logits, v = Policy(args.latent_dim).apply(params, *obs)
            a = jax.random.categorical(ka, logits)
            nxt = jax.vmap(env.step, in_axes=(None, 0, 0))(p, s[0], a)
            end = nxt.last()

            def select(old, new):
                return jnp.where(end.reshape((n,) + (1,) * (old.ndim - 1)), new, old)

            # Reset states are independent; only consume those for terminated lanes.
            new_state = jax.tree.map(select, (nxt, s[1]), reset(kr))
            return (new_state, key), (*obs, a, logp(logits, a), v, nxt.reward, end)

        (state, key), history = jax.lax.scan(simulate, (state, key), None, length=args.rollout)
        *base, rewards, ends = history
        bootstrap = Policy(args.latent_dim).apply(params, *inputs(state))[1]
        adv = advantages(rewards, ends, base[-1], bootstrap)
        flat = jax.tree.map(
            lambda a: a.reshape(size, *a.shape[2:]),
            (*base, (adv - adv.mean()) / (adv.std() + 1e-8), adv + base[-1]),
        )

        def epoch(carry, _):
            params, optimizer, key = carry
            key, k = jax.random.split(key)
            ids = jax.random.permutation(k, size).reshape(-1, args.batch)

            def mb(carry, idx):
                params, optimizer = carry
                batch = jax.tree.map(lambda t: t[idx], flat)
                (_, metrics), grad = jax.value_and_grad(loss, has_aux=True)(params, batch, args.latent_dim)
                updates, optimizer = opt.update(grad, optimizer, params)
                return (optax.apply_updates(params, updates), optimizer), metrics

            (params, optimizer), metrics = jax.lax.scan(mb, (params, optimizer), ids)
            return (params, optimizer, key), metrics.mean(0)

        (params, optimizer, key), metrics = jax.lax.scan(
            epoch, (params, optimizer, key), None, length=args.epochs
        )
        return (params, optimizer, state, key), jnp.concatenate(
            (jnp.stack((ends.sum(), (rewards > 0).sum(), rewards.sum())), metrics.mean(0))
        )

    block = jax.jit(lambda c: jax.lax.scan(update, c, None, length=args.block))
    carry = (params, optimizer, state, key)
    done = 0
    latest = dest / "resume.json"
    if latest.exists():
        d = json.loads(latest.read_text())
        ck = dest / d["file"]
        if sha(ck) != d["sha"]:
            raise ValueError("checkpoint mismatch")
        carry = jax.device_put(from_bytes(carry, ck.read_bytes()))
        done = d["update"]
    assert args.updates % args.block == 0
    print(args.arm, jax.devices(), size, args.updates, flush=True)
    started = monotonic()
    while done < args.updates:
        tick = monotonic()
        carry, m = block(carry)
        m = np.asarray(m)
        if not np.isfinite(m).all():
            raise FloatingPointError(m)
        done += args.block
        completed, success, reward = m[:, :3].sum(0)
        metrics = dict(
            update=done,
            steps=done * size,
            completed=int(completed),
            success_rate=float(success / max(completed, 1)),
            mean_return=float(reward / max(completed, 1)),
            entropy=float(m[:, 5].mean()),
            kl=float(m[:, 6].mean()),
            sps=round(size * args.block / (monotonic() - tick)),
            seconds=round(monotonic() - started, 2),
        )
        print(json.dumps(metrics), flush=True)
        with (dest / "train.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")
        if done % args.save_every == 0 or done in (args.block, args.updates):
            ck = dest / f"learner-{done}.msgpack"
            durable_bytes(ck, to_bytes(carry))
            durable_bytes(dest / f"policy-{done}.msgpack", to_bytes(carry[0]))
            prev = json.loads(latest.read_text()) if latest.exists() else None
            atomic(latest, dict(update=done, file=ck.name, sha=sha(ck), steps=done * size))
            if prev and prev["file"] != ck.name:
                (dest / prev["file"]).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent-dim", type=int, choices=[0, 32, 64], default=0)
    parser.add_argument("--arm", choices=["teacher", "goal"], required=True)
    parser.add_argument("--root", type=Path, default=Path("runs/xland_teacher"))
    parser.add_argument("--dropout", type=float, default=0.1)
    for k, v in dict(
        worlds=1024, rollout=32, batch=2048, epochs=4, updates=920, block=10, save_every=100, seed=42
    ).items():
        parser.add_argument("--" + k, type=int, default=v)
    train(parser.parse_args())
