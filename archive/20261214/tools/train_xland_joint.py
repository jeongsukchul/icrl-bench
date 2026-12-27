"""Train XLand history PPO from scratch. Hidden rules only label the auxiliary loss."""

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
from xland_trials import SOURCE, load_model

from icrl_bench.artifacts import atomic, durable_bytes, log, sha
from icrl_bench.envs.xland import CHUNK, ENV, K, T, data
from icrl_bench.imitation.xland_posterior import METHODS
from icrl_bench.inference.spec import xland_metadata
from icrl_bench.learners.ppo.xland import logp
from icrl_bench.learners.ppo.xland_joint import (
    ACTOR,
    MATCHED,
    TRAIN_ARMS,
    code,
    init,
    method,
    objective,
    readout,
)
from icrl_bench.pipelines.xland import current, encode, summary

ROOT = Path("runs/xland_joint")


def gae(r, v, valid, terminal, bootstrap):
    def step(carry, inputs):
        a, nv = carry
        reward, value, use = inputs
        delta = reward + 0.99 * nv - value
        adv = delta + 0.99 * 0.95 * a
        return (jnp.where(use, adv, a), jnp.where(use, value, nv)), jnp.where(use, adv, 0.0)

    start = (jnp.zeros_like(bootstrap), jnp.where(terminal, 0.0, bootstrap))
    return jax.lax.scan(step, start, (r, v, valid), reverse=True)[1]


def build(args, env, base, opt):
    n = args.envs

    def reset(key, rs):
        return env.reset(base.replace(ruleset=rs), key)

    def begin(tasks, key):
        a, b, c = jax.random.split(key, 3)
        ids = jax.random.randint(a, (n,), 0, len(tasks.goal))
        ts = jax.vmap(reset)(jax.random.split(b, n), jax.tree.map(lambda t: t[ids], tasks))
        zero = jnp.zeros(n, jnp.int32)
        return ts, ids, zero, zero, jnp.zeros((n, 369)), jnp.zeros((n, T, 540)), jnp.zeros((n, T), bool), c

    def context(p, state, goal):
        ts, ids, ep, block, prev, tokens, mask, key = state
        i = ep * 3 + block
        idx = (jnp.arange(n), i)
        token = jnp.concatenate((prev, jax.vmap(current)(ts.observation, goal, block)), axis=-1)
        tokens = tokens.at[idx].set(token)
        mask = mask.at[idx].set(True)
        keys = jax.random.split(jax.random.fold_in(key, 93), n)
        h, z, component, weight = code(p, args.arm, tokens, mask, i, keys)
        return readout(args.arm, h, z, keys), dict(
            tokens=tokens, mask=mask, index=i, goal=goal, keys=keys, component=component, weight=weight
        )

    def collect(p, state, tasks, targets):
        ts, ids, ep, block, prev, tokens, mask, key = state
        next_key, act_key, task_key, reset_key, train_key = jax.random.split(key, 5)
        goal = tasks.goal[ids]
        z, b = context(p, state, goal)

        def step(carry, k):
            t, alive = carry
            obs = t.observation
            logits, v = ACTOR.apply(p["actor"], obs, z, goal)
            a = jax.random.categorical(k, logits)
            nxt = jax.vmap(env.step, in_axes=(None, 0, 0))(base, t, a)
            return (nxt, alive & ~nxt.last()), (
                obs,
                a,
                nxt.observation,
                nxt.reward * alive,
                alive,
                v,
                logp(logits, a),
            )

        (nxt, live), seq = jax.lax.scan(step, (ts, jnp.ones(n, bool)), jax.random.split(act_key, CHUNK))
        obs, a, after, r, valid, v, old = seq
        end = ~live
        terminal = end & (ep == K - 1)
        newids = jnp.where(terminal, jax.random.randint(task_key, (n,), 0, len(tasks.goal)), ids)
        reset_ts = jax.vmap(reset)(jax.random.split(reset_key, n), jax.tree.map(lambda t: t[newids], tasks))

        def choose(a, b):
            return jnp.where(end.reshape((n,) + (1,) * (a.ndim - 1)), a, b)

        nxt = jax.tree.map(choose, reset_ts, nxt)
        prev = jnp.concatenate((jax.vmap(summary, in_axes=1)(*seq[:5]), end[:, None]), -1)
        next_state = (
            nxt,
            newids,
            (ep + end) % K,
            jnp.where(end, 0, block + 1),
            jnp.where(terminal[:, None], 0.0, prev),
            jnp.where(terminal[:, None, None], 0.0, b["tokens"]),
            b["mask"] & ~terminal[:, None],
            next_key,
        )
        ng = tasks.goal[newids]
        nz, _ = context(p, next_state, ng)
        boot = ACTOR.apply(p["actor"], nxt.observation, nz, ng)[1]
        adv = gae(r, v, valid, terminal, boot)
        ret = adv + v
        mean = adv.sum() / valid.sum()
        std = jnp.sqrt((((adv - mean) ** 2) * valid).sum() / valid.sum() + 1e-8)
        changed = (obs[:, :, 3, 2] != after[:, :, 3, 2]).any(-1)
        samples = dict(
            obs=obs,
            actions=a,
            old=old,
            v=v,
            adv=(adv - mean) / std,
            ret=ret,
            valid=valid,
            reward=r,
            changed=changed,
        )
        b.update(jax.tree.map(lambda x: x.swapaxes(0, 1), samples))
        b["target"] = targets[ids]
        counts = jnp.stack((valid.sum(), end.sum(), (r > 0).sum(), r.sum()))
        return next_state, b, train_key, counts

    def update(carry, _, tasks, targets):
        p, s, state = carry
        state, b, key, counts = collect(p, state, tasks, targets)

        def minibatch(ps, pair):
            p, s = ps
            ix, k = pair
            batch = jax.tree.map(lambda x: x[ix], b)
            (_, metrics), grad = jax.value_and_grad(objective, has_aux=True)(
                p, args.arm, batch, k, args.posterior, args.ip
            )
            delta, s = opt.update(grad, s, p)
            return (optax.apply_updates(p, delta), s), metrics

        a, c = jax.random.split(key)
        ix = jax.vmap(lambda k: jax.random.permutation(k, n))(jax.random.split(a, args.epochs)).reshape(
            -1, args.batch
        )
        (p, s), metrics = jax.lax.scan(minibatch, (p, s), (ix, jax.random.split(c, len(ix))))
        return (p, s, state), jnp.concatenate((counts, metrics.mean(0), metrics[: n // args.batch][0, 3:4]))

    return jax.jit(begin), jax.jit(
        lambda carry, tasks, targets: jax.lax.scan(
            lambda c, i: update(c, i, tasks, targets), carry, None, length=args.block
        )
    )


def train(args):
    assert args.envs % args.batch == 0
    folder = args.root / args.arm / str(args.seed)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(args), root=str(args.root), train=sha(SOURCE / "train.npz"))
    if args.arm in MATCHED:
        cfg.update(xland_metadata(args.arm))
    tasks = data(SOURCE, "train")
    if method(args.arm) in METHODS:
        teacher = load_model(args.seed, "teacher")
        cfg["encoder"] = sha(SOURCE / "teacher" / str(args.seed) / "policy-920.msgpack")
        y = encode(teacher, tasks)
        targets = (y - y.mean(0)) / jnp.maximum(y.std(0), 0.01)
    else:
        targets = jnp.zeros((len(tasks.goal), 64))
    if (folder / "config.json").exists() and json.loads((folder / "config.json").read_text()) != cfg:
        raise ValueError("config mismatch")
    atomic(folder / "config.json", cfg)
    env, base = x.make(ENV)
    assert base.max_steps == 3 * CHUNK
    p = init(args.seed, args.arm)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(args.lr, eps=1e-5))
    begin, run = build(args, env, base, opt)
    carry = (p, opt.init(p), begin(tasks, jax.random.PRNGKey(args.seed + 9123)))
    ck = folder / "learner.msgpack"
    steps = updates = 0
    if ck.exists():
        carry, steps, updates = from_bytes((carry, steps, updates), ck.read_bytes())
        carry = jax.device_put(carry)
    print(args.arm, args.seed, jax.devices(), steps, flush=True)
    start = monotonic()
    while steps < args.steps:
        t = monotonic()
        carry, out = run(carry, tasks, targets)
        out = np.asarray(out)
        if not np.isfinite(out).all() or np.abs(out[:, -1]).max() > 1e-4:
            raise FloatingPointError(out)
        count, done, success, reward = out[:, :4].sum(0)
        steps += int(count)
        updates += args.block
        metrics = dict(
            zip(
                ["actor", "value", "entropy", "kl", "posterior", "ip", "first_kl"],
                map(float, out[:, 4:].mean(0)),
            )
        )
        log(
            folder,
            dict(
                steps=steps,
                rollouts=updates,
                optimizer_updates=updates * args.epochs * (args.envs // args.batch),
                success_rate=float(success / max(done, 1)),
                reward=float(reward / max(done, 1)),
                sps=int(count / (monotonic() - t)),
                elapsed=round(monotonic() - start, 2),
                **metrics,
            ),
        )
        if updates % 100 == 0 or steps >= args.steps or updates == args.block:
            durable_bytes(ck, to_bytes((carry, steps, updates)))
    durable_bytes(folder / "model.msgpack", to_bytes(carry[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--arm", choices=TRAIN_ARMS, required=True)
    for k, v in dict(
        seed=42, envs=512, batch=64, steps=30_000_000, epochs=4, block=5, lr=0.0003, posterior=0.1, ip=0.1
    ).items():
        parser.add_argument("--" + k, type=type(v), default=v)
    train(parser.parse_args())
