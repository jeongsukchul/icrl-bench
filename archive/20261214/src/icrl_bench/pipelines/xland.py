"""Causal XLand observations, context labels and closed-loop rollouts."""

import jax
import jax.numpy as jnp

from icrl_bench.envs.xland import BLOCKS, CHUNK, ENV, K, T
from icrl_bench.learners.ppo.xland import ActorCritic, Context, tile_id


def encode(weights, rs, hidden=False):
    return Context(64).apply(
        {"params": weights["context"]}, rs.goal, jnp.zeros_like(rs.rules) if hidden else rs.rules
    )


def seen(ids, valid):
    return jnp.zeros(156, jnp.int32).at[ids].max(valid.astype(jnp.int32))[36:]


def summary(obs, action, after, reward, valid):
    front = tile_id(obs[:, 3, 2])
    new = tile_id(after[:, 3, 2])
    interact = valid & (action >= 3)
    hist = (jax.nn.one_hot(action, 6) * valid[:, None]).sum(0)
    return jnp.concatenate(
        (
            seen(front, valid),
            seen(front, interact),
            seen(new, interact & (new != front)),
            hist / CHUNK,
            jnp.array([reward.sum(), valid.mean()]),
        )
    )


def current(obs, goal, block):
    return jnp.concatenate(
        (
            seen(tile_id(obs).reshape(-1), jnp.ones(25, bool)),
            jax.nn.one_hot(goal[:3], 16).reshape(-1),
            jax.nn.one_hot(block, BLOCKS),
        )
    )


def marginal_logits(logits):
    """Log probabilities of the equal mixture over a latent particle axis."""
    return jax.scipy.special.logsumexp(jax.nn.log_softmax(logits), axis=-2) - jnp.log(logits.shape[-2])


def runner(predict=None, public_goal=False, marginal=False):
    import xminigrid as x

    env, p = x.make(ENV)
    assert p.max_steps == CHUNK * BLOCKS
    actor = ActorCritic(64)

    def one(rs, keys, params, public_z, inference, noise):
        args = p.replace(ruleset=rs)

        def step(carry, key):
            ts, alive, z = carry

            def evaluate_one(code):
                return actor.apply(
                    {"params": params}, ts.observation, code, rs.goal if public_goal else None
                )[0]

            logits = marginal_logits(jax.vmap(evaluate_one)(z)) if marginal else evaluate_one(z)
            a = jax.random.categorical(key, logits)
            nxt = env.step(args, ts, a)
            return (nxt, alive & ~nxt.last(), z), (
                ts.observation,
                a,
                nxt.observation,
                nxt.reward * alive,
                alive,
            )

        def chunk(carry, i):
            ts, alive, prev, tokens, mask = carry
            b = i % BLOCKS
            token = jnp.concatenate((prev, current(ts.observation, rs.goal, b)))
            tokens = tokens.at[i].set(jnp.where(alive, token, 0))
            mask = mask.at[i].set(alive)
            z = (
                public_z
                if predict is None
                else predict(inference, tokens, mask, i, jax.random.fold_in(noise, i))
            )
            keys_i = jax.random.split(keys[i // BLOCKS, 1], p.max_steps).reshape(BLOCKS, CHUNK, 2)[b]
            (nxt, live, _), seq = jax.lax.scan(step, (ts, alive, z), keys_i)
            done = alive & ~live
            update = jnp.concatenate((summary(*seq), done[None]))
            prev = jnp.where(alive, update, prev)
            nxt = jax.lax.cond(
                b == BLOCKS - 1,
                lambda: env.reset(args, keys[jnp.minimum(i // BLOCKS + 1, K - 1), 0]),
                lambda: nxt,
            )
            return (nxt, live | (b == BLOCKS - 1), prev, tokens, mask), (seq[3].sum(), seq[4].sum(), z)

        ts = env.reset(args, keys[0, 0])
        prev = jnp.zeros(369)
        width = prev.size + current(ts.observation, rs.goal, 0).size
        init = (ts, jnp.bool_(True), prev, jnp.zeros((T, width)), jnp.zeros(T, bool))
        (_, _, _, xseq, valid), (r, lengths, z) = jax.lax.scan(chunk, init, jnp.arange(T))
        return xseq, valid, r.reshape(K, BLOCKS).sum(1), lengths.reshape(K, BLOCKS).sum(1), z

    return jax.jit(jax.vmap(one, in_axes=(0, 0, None, 0, None, 0)))
