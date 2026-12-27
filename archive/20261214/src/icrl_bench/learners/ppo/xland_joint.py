"""Public-history PPO with optional privileged code supervision and interaction prediction."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from icrl_bench.imitation.xland_posterior import METHODS, Head, History, draw, head_loss
from icrl_bench.inference.readout import read_candidates
from icrl_bench.inference.spec import XLAND_MATCHED as MATCHED
from icrl_bench.inference.spec import XLAND_NFE
from icrl_bench.learners.ppo.xland import ActorCritic, logp

ARMS = ("direct", "det", "gaussian", "fm", "gmm", "direct_ip")
SKIP_ARMS = ("fm_skip", "noise_skip", "detach_skip")
TRAIN_ARMS = ARMS + SKIP_ARMS + tuple(MATCHED)
ACTOR = ActorCritic(64)


def method(arm):
    if arm in MATCHED:
        return MATCHED[arm].estimator
    if arm not in TRAIN_ARMS:
        raise ValueError(f"Unknown XLand arm {arm!r}")
    return "fm" if arm in SKIP_ARMS else arm


def readout(arm, h, z, keys):
    """Only the actor and V get this code. IP always predicts from the original z."""
    if arm not in SKIP_ARMS:
        return z
    if arm == "detach_skip":
        z = jax.lax.stop_gradient(z)
    if arm == "noise_skip":
        z = jnp.tanh(jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(k, 187), (64,)))(keys))
    return jnp.concatenate((jnp.tanh(h), z), axis=-1)


class Interaction(nn.Module):
    @nn.compact
    def __call__(self, z, front, actions):
        # Predict immediate reward occurrence and changes to the observed tile after the action.
        features = jnp.concatenate(
            (
                z,
                jax.nn.one_hot(front[..., 0], 13),
                jax.nn.one_hot(front[..., 1], 12),
                jax.nn.one_hot(actions, 6),
            ),
            axis=-1,
        )
        return nn.Dense(2)(nn.silu(nn.Dense(64)(features)))


def init(seed, arm):
    a, b, c, d = jax.random.split(jax.random.PRNGKey(seed), 4)
    z = jnp.zeros((1, 64))
    actor_z = jnp.zeros((1, 128)) if arm in SKIP_ARMS else z
    arm = method(arm)
    p = {
        "history": History().init(a, jnp.zeros((1, 60, 540)), jnp.ones((1, 60), bool)),
        "actor": ACTOR.init(b, jnp.zeros((1, 5, 5, 2), jnp.uint8), actor_z, jnp.zeros((1, 5), jnp.uint8)),
    }
    if arm in METHODS:
        p["head"] = Head(arm).init(c, z, z, z[:, :1])
    if arm != "direct":
        p["ip"] = Interaction().init(d, z, jnp.zeros((1, 2), int), jnp.zeros(1, int))
    return p


def encode_history(p, tokens, mask, index):
    return History().apply(p["history"], tokens, mask)[jnp.arange(len(tokens)), index]


def draw_candidates(head, estimator, h, keys, particles):
    """Use the original key for particle zero and stable per-lane keys for the rest."""
    if estimator not in ("fm", "gaussian") or particles < 1:
        raise ValueError("Multi-particle XLand requires FM or Gaussian")

    def lane(summary, key):
        def proposal(i):
            k = jax.lax.cond(i == 0, lambda: key, lambda: jax.random.fold_in(key, i))
            return jnp.tanh(draw(head, estimator, summary, k, nfe=XLAND_NFE))

        return jax.vmap(proposal)(jnp.arange(particles))

    return jax.vmap(lane)(h, keys)


def matched_code(head, spec, h, keys):
    """Replay from the stored keys, independent of PPO minibatch order."""
    if spec.readout not in ("mean", "sample"):
        raise ValueError("XLand supports matched sample and mean readouts")
    codes = draw_candidates(head, spec.estimator, h, keys, spec.particles)

    def select(candidates, key):
        selection_key = jax.random.fold_in(key, spec.particles)
        return read_candidates(candidates[None], spec, selection_key)[0][0]

    return jax.vmap(select)(codes, keys)


def code(p, arm, tokens, mask, index, keys, component=None):
    spec = MATCHED.get(arm)
    arm = method(arm)
    h = encode_history(p, tokens, mask, index)
    choice = jnp.zeros(len(h), jnp.int32)
    weight = jnp.zeros(len(h))
    if spec is not None:
        return h, matched_code(p["head"], spec, h, keys), choice, weight
    if arm == "gmm":
        logw, mu, ls = Head(arm).apply(p["head"], h)
        pair = jax.vmap(jax.random.split)(keys)
        if component is None:
            choice = jax.vmap(jax.random.categorical)(pair[:, 1], logw)
        else:
            choice = component
        ix = (jnp.arange(len(h)), choice)
        weight = logw[ix]
        noise = jax.vmap(lambda k: jax.random.normal(k, (64,)))(pair[:, 0])
        z = mu[ix] + jnp.exp(ls[ix]) * noise
    elif arm in METHODS:
        z = jax.vmap(lambda x, k: draw(p["head"], arm, x, k))(h, keys)
    else:
        z = h
    return h, jnp.tanh(z), choice, weight


def objective(p, arm, b, key, posterior_weight, ip_weight):
    h, z, _, weight = code(p, arm, b["tokens"], b["mask"], b["index"], b["keys"], b["component"])
    obs = b["obs"]
    codes = jnp.broadcast_to(z[:, None, :], (*obs.shape[:2], 64))
    value_input = readout(arm, h, z, b["keys"])
    actor_codes = jnp.broadcast_to(value_input[:, None, :], (*obs.shape[:2], value_input.shape[-1]))
    logits, v = ACTOR.apply(p["actor"], obs, actor_codes, b["goal"][:, None, :])
    d = logp(logits, b["actions"]) - b["old"]
    # Include the sampled categorical decision once, jointly with the first action.
    d = d.at[:, 0].add(weight - b["weight"])
    ratio = jnp.exp(d)
    adv = b["adv"]
    valid = b["valid"]

    def mean(x):
        return (x * valid).sum() / valid.sum()

    actor = -mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv))
    vclip = b["v"] + jnp.clip(v - b["v"], -0.2, 0.2)
    critic = 0.5 * mean(jnp.maximum((v - b["ret"]) ** 2, (vclip - b["ret"]) ** 2))
    entropy = mean(optax.softmax_cross_entropy(logits, jax.nn.softmax(logits)))
    arm = method(arm)
    aux = ip = jnp.array(0.0)
    if arm in METHODS:
        aux = head_loss(p["head"], arm, h[:, None], jnp.ones((len(h), 1)), b["target"], key)
    if arm != "direct":
        pred = Interaction().apply(p["ip"], codes, obs[:, :, 3, 2], b["actions"])
        labels = jnp.stack((b["reward"] > 0, b["changed"]), -1).astype(float)
        ip = mean(optax.sigmoid_binary_cross_entropy(pred, labels).mean(-1))
    total = actor + 0.5 * critic - 0.01 * entropy + posterior_weight * aux + ip_weight * ip
    return total, jnp.stack((actor, critic, entropy, mean(ratio - 1 - d), aux, ip))
