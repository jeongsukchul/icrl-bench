"""Finite-horizon, reward-only categorical PPO for XLand's public view."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax


def tile_id(tile):
    return tile[..., 0].astype(jnp.int32) * 12 + tile[..., 1]


def context_slots(goal, rules):
    """One goal and up to four pairs of input tiles, zero for absent operands."""
    binary = (rules[..., 0] >= 3) & (rules[..., 0] <= 7)
    return jnp.concatenate(
        (
            tile_id(goal[..., 1:3])[..., None],
            tile_id(rules[..., 1:3]),
            jnp.where(binary, tile_id(rules[..., 3:5]), 0),
        ),
        axis=-1,
    )


class Context(nn.Module):
    latent_dim: int = 0

    @nn.compact
    def __call__(self, g, r):
        def tokens(a):
            return jax.nn.one_hot(a, 16).reshape((*a.shape[:-1], -1))

        h = nn.relu(nn.Dense(48)(tokens(r)))
        h = jnp.sum(h * (r[..., 0:1] != 0), axis=-2)
        x = jnp.concatenate((tokens(g), h), axis=-1)
        if self.latent_dim:
            return jnp.tanh(nn.Dense(self.latent_dim)(x))
        # Structural slots + learned features, independent of reset and agent state.
        return jnp.concatenate((context_slots(g, r) / 156.0, jnp.tanh(nn.Dense(23)(x))), axis=-1)


class ActorCritic(nn.Module):
    latent_dim: int = 0

    @nn.compact
    def __call__(self, obs, z, public_goal=None):
        if self.latent_dim:
            # Learned spatial attention. Only public tiles and the continuous code are available.
            tile = nn.Embed(13, 16)(obs[..., 0]) + nn.Embed(12, 16)(obs[..., 1])
            queries = nn.Dense(48)(z).reshape((*z.shape[:-1], 3, 16))
            scores = jnp.einsum("...ijd,...hd->...ijh", tile, queries)
            spatial = jnp.concatenate(
                (
                    jax.nn.one_hot(jnp.minimum(obs[..., 0], 3), 4),
                    jnp.tanh(scores),
                ),
                axis=-1,
            )
            if public_goal is not None:
                match = tile_id(obs) == tile_id(public_goal[..., 1:3])[..., None, None]
                spatial = jnp.concatenate((spatial, match[..., None]), axis=-1)
            x = jnp.concatenate((spatial.reshape((*z.shape[:-1], -1)), z), axis=-1)
        else:
            ids = tile_id(obs)
            # Reconstruct the categorical slots of the supplied code only.
            slots = jnp.rint(z[..., :9] * 156.0).astype(jnp.int32)
            match = (ids[..., None] == slots[..., None, None, :]) & (ids[..., None] > 2 * 12 + 11)
            spatial = jnp.stack(
                (
                    ids == 0,
                    obs[..., 0] == 2,
                    obs[..., 0] >= 3,
                    match[..., 0],
                    match[..., 1:5].any(-1),
                    match[..., 5:].any(-1),
                ),
                axis=-1,
            )
            x = jnp.concatenate(
                (spatial.reshape((*z.shape[:-1], -1)).astype(jnp.float32), z[..., 9:]), axis=-1
            )
        for _ in range(2):
            x = nn.tanh(nn.Dense(128)(x))
        logits = nn.Dense(6, kernel_init=nn.initializers.orthogonal(0.01))(x)
        return logits, nn.Dense(1)(x)[..., 0]


class Policy(nn.Module):
    latent_dim: int = 0

    @nn.compact
    def __call__(self, obs, goal, rules):
        z = Context(self.latent_dim, name="context")(goal, rules)
        return ActorCritic(self.latent_dim, name="actor_critic")(obs, z)


def advantages(rewards, ends, values, bootstrap, gamma=0.99, lam=0.95):
    def step(carry, inputs):
        adv, next_v = carry
        reward, end, v = inputs
        adv = reward + gamma * (1 - end.astype(v.dtype)) * (next_v + lam * adv) - v
        return (adv, v), adv

    return jax.lax.scan(step, (jnp.zeros_like(bootstrap), bootstrap), (rewards, ends, values), reverse=True)[
        1
    ]


def logp(logits, action):
    return jnp.take_along_axis(jax.nn.log_softmax(logits), action[..., None], axis=-1)[..., 0]


def loss(params, batch, latent_dim=0):
    o, g, r, a, old, v, adv, returns = batch
    logits, pred = Policy(latent_dim).apply(params, o, g, r)
    delta = logp(logits, a) - old
    ratio = jnp.exp(delta)
    actor = -jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv).mean()
    critic = (
        0.5 * jnp.maximum((pred - returns) ** 2, (v + jnp.clip(pred - v, -0.2, 0.2) - returns) ** 2).mean()
    )
    ent = optax.softmax_cross_entropy(logits, jax.nn.softmax(logits)).mean()
    return actor + 0.5 * critic - 0.01 * ent, jnp.stack((actor, critic, ent, (ratio - 1 - delta).mean()))
