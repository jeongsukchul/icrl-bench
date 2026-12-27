"""Released SCARED's sequence encoder, policy and twin sets of critics in JAX."""

import math
from itertools import count
from typing import NamedTuple

import jax
import jax.numpy as jnp

WIDTH = 256
HEADS = 8
LAYERS = 3
FF_WIDTH = 1024
TSTEP_WIDTH = 512
DROPOUT = 0.05
FF_DROPOUT = 0.05
CRITICS = 4
GAMMAS = (0.1, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999)
PAD = 4.0
TFORMER = "traj_encoder.tformer"
ENCODERS = ("transformer", "mlp")
TRAINABLE_PREFIXES = ("tstep_encoder.", "traj_encoder.", "critics.", "cost_critics.", "actor.")
TARGET_PREFIXES = ("target_critics.", "target_cost_critics.", "target_actor.")
SCORER_PREFIXES = ("maximized_critics.", "maximized_cost_critics.")


def configure_paper_model():
    global WIDTH, HEADS, LAYERS, TSTEP_WIDTH, FF_WIDTH, FF_DROPOUT
    WIDTH, HEADS, LAYERS = 64, 8, 4
    TSTEP_WIDTH, FF_WIDTH, FF_DROPOUT = 64, 256, 0.0


def gammas():
    return jnp.asarray(GAMMAS, dtype=jnp.float32)


def zeros_like(tree):
    return jax.tree.map(jnp.zeros_like, tree)


def linear(weights, prefix, x):
    y = x @ weights[prefix + ".weight"].T
    bias = weights.get(prefix + ".bias")
    return y if bias is None else y + bias


def normalize(weights, prefix, x):
    centered = x - x.mean(axis=-1, keepdims=True)
    normalized = centered * jax.lax.rsqrt(jnp.mean(centered ** 2, axis=-1, keepdims=True) + 1e-5)
    return weights[prefix + ".weight"] * normalized + weights[prefix + ".bias"]


def update_input_norm(state, features):
    valid = (~(features == PAD).all(axis=-1, keepdims=True)).astype(features.dtype)
    count = jnp.maximum(valid.sum(), 1)
    values = features * valid
    t = state["_t"] + 1
    rate = 1e-4 / (1.0 - (1.0 - 1e-4) ** t)
    return {
        "_t": t,
        "mu": (1.0 - rate) * state["mu"] + rate * values.sum(axis=(0, 1)) / count,
        "nu": (1.0 - rate) * state["nu"] + rate * (values ** 2).sum(axis=(0, 1)) / count,
    }


def timestep(weights, norm, features):
    sigma = jnp.nan_to_num(jnp.sqrt(norm["nu"] - norm["mu"] ** 2 + 1e-5)).clip(1e-3, 1e6)
    scaled = jnp.clip((features - norm["mu"]) / sigma, -1e4, 1e4)
    x = jnp.where((sigma > 0.01) & ~jnp.isnan(scaled), scaled, features - jnp.nan_to_num(norm["mu"]))
    prefix = "tstep_encoder.base"
    x = jax.nn.leaky_relu(linear(weights, prefix + ".in_layer", x))
    x = jax.nn.leaky_relu(linear(weights, prefix + ".layers.0", x))
    return normalize(weights, "tstep_encoder.out_norm.norm", linear(weights, prefix + ".out_layer", x))


def _unit(x):
    return x / jnp.maximum(jnp.linalg.norm(x), 1e-12)


def layer_prefix(index):
    return f"{TFORMER}.layers.{index}"


def advance_spectral(weights, spectral):
    result = dict(spectral)
    for name in spectral:
        if name.endswith(".v"):
            prefix = name[:-2]
            weight = weights[prefix + ".weight"]
            u = _unit(weight @ spectral[name])
            result[prefix + ".u"] = u
            result[name] = _unit(weight.T @ u)
    return result


def _spectral_linear(weights, spectral, prefix, x):
    weight = weights[prefix + ".weight"]
    sigma = spectral[prefix + ".u"] @ (weight @ spectral[prefix + ".v"])
    y = x @ (weight * (weights[prefix + ".gamma"] / sigma)).T
    bias = weights.get(prefix + ".bias")
    return y if bias is None else y + bias


def _positional(positions):
    frequencies = jnp.exp(jnp.arange(0, WIDTH, 2, dtype=jnp.float32) * (-math.log(10_000.0) / WIDTH))
    theta = positions[..., None] * frequencies
    return jnp.stack((jnp.sin(theta), jnp.cos(theta)), axis=-1).reshape((*positions.shape, WIDTH))


class RowKeys(NamedTuple):
    """Match the reference random streams when fusing logical microbatches."""

    keys: jax.Array

    def fold(self, tag):
        return RowKeys(jax.vmap(lambda k: jax.random.fold_in(k, tag))(self.keys))

    def split(self, count):
        keys = jax.vmap(lambda k: jax.random.split(k, count))(self.keys)
        return tuple(RowKeys(k) for k in keys.swapaxes(0, 1))


def draw_rows(key, shape, sample):
    if not isinstance(key, RowKeys):
        return sample(key, shape)
    n = key.keys.shape[0]
    if shape[0] % n:
        raise ValueError("RNG streams must evenly partition the logical batch")
    subshape = (shape[0] // n, *shape[1:])
    return jax.vmap(lambda k: sample(k, subshape))(key.keys).reshape(shape)


def _layer_keys(key, n):
    if key is None:
        return (None,) * n
    return key.split(n) if isinstance(key, RowKeys) else jax.random.split(key, n)


def _dropout(x, key, rate=DROPOUT):
    keep = 1.0 - rate
    if key is None or not rate:
        return x
    mask = draw_rows(key, x.shape, lambda k, s: jax.random.bernoulli(k, keep, s))
    return jnp.where(mask, x / keep, 0)


def _qkv(weights, spectral, prefix, x):
    normalized = normalize(weights, prefix + ".norm1.norm", x)
    projected = _spectral_linear(weights, spectral, prefix + ".attention_layer.qkv_projection", normalized)
    # AMAGO packs (QKV, head dimension, heads) before rearranging into head-major order.
    shapes = (*x.shape[:-1], 3, WIDTH // HEADS, HEADS)
    return jnp.split(projected.reshape(shapes).swapaxes(-1, -2), 3, axis=-3)


def _finish_layer(weights, spectral, prefix, x, attended, key):
    scaler = weights[prefix + ".attention_layer.head_scaler"].reshape((HEADS, 1))
    y = (scaler * attended).reshape(x.shape)
    y = _spectral_linear(weights, spectral, prefix + ".attention_layer.out_projection", y)
    x = x + normalize(weights, prefix + ".norm2.norm", y)
    y = normalize(weights, prefix + ".norm3.norm", x)
    y = jax.nn.leaky_relu(_spectral_linear(weights, spectral, prefix + ".ff1", y))
    y = normalize(weights, prefix + ".norm4.norm", y)
    return x + _dropout(_spectral_linear(weights, spectral, prefix + ".ff2", y), key, FF_DROPOUT)


def feedforward(weights, norm, features, key=None):
    """The AMAGO FFTrajEncoder maps each timestep independently."""
    dropout_count = 2 * LAYERS + 2
    keys = _layer_keys(key, dropout_count)
    x = timestep(weights, norm, features)
    x = _dropout(jax.nn.leaky_relu(linear(weights, "traj_encoder.traj_emb", x)), keys[0])
    for index in range(LAYERS):
        prefix = f"traj_encoder.traj_blocks.{index}"
        y = _dropout(jax.nn.leaky_relu(linear(weights, prefix + ".ff1", x)), keys[2 * index + 1])
        x = x + _dropout(jax.nn.leaky_relu(linear(weights, prefix + ".ff2", y)), keys[2 * index + 2])
    x = linear(weights, "traj_encoder.traj_last", x)
    return _dropout(normalize(weights, "traj_encoder.norm.norm", x), keys[-1])


def _self_attention(q, k, v, implementation, mask=None):
    if mask is not None:
        return jax.nn.dot_product_attention(q, k, v, mask=mask, implementation="xla")
    if implementation in ("xla_block", "xla_block256"):
        # Each causal query block sees its entire prefix and has no use for
        # keys beyond the block. This reduces the dense attention workspace.
        blocks = []
        length = q.shape[1]
        block_size = 256 if implementation == "xla_block256" else 512
        for start in range(0, length, block_size):
            stop = min(start + block_size, length)
            visible = jnp.arange(stop)[None, :] <= jnp.arange(start, stop)[:, None]
            blocks.append(jax.nn.dot_product_attention(q[:, start:stop], k[:, :stop], v[:, :stop],
                                                       mask=visible, implementation="xla"))
        return jnp.concatenate(blocks, axis=1)
    if implementation == "cudnn":
        length = q.shape[1]
        padding = ((0, 0), (0, (-length) % 8), (0, 0), (0, 0))
        inputs = (jnp.pad(x, padding).astype(jnp.bfloat16) for x in (q, k, v))
        # Causality hides the right padding from real queries. Drop the extra output rows.
        output = jax.nn.dot_product_attention(*inputs, is_causal=True, implementation="cudnn")
        return output[:, :length].astype(q.dtype)
    return jax.nn.dot_product_attention(q, k, v, is_causal=True, implementation="xla")


def sequence(weights, spectral, norm, features, key=None, *, encoder="transformer", attention="xla",
             positions=None, mask=None, rematerialize=True, packing=None):
    """Full causal encoding. The same dropout key can replay the target and gradient passes."""
    if encoder == "mlp":
        return feedforward(weights, norm, features, key)
    keys = _layer_keys(key, LAYERS + 1)
    if positions is None:
        positions = jnp.arange(features.shape[1], dtype=jnp.float32)
    x = linear(weights, TFORMER + ".inp", timestep(weights, norm, features))
    x = _dropout(x + _positional(positions), keys[0])

    def layers(x):
        return _layers(weights, spectral, x, keys, attention, mask, rematerialize)

    if packing is None:
        return layers(x)
    if mask is not None or FF_DROPOUT:
        raise ValueError("Length buckets require causal attention and zero FF dropout")
    return packing.encode(layers, x)


def _layers(weights, spectral, x, keys, attention, mask, rematerialize):
    for index in range(LAYERS):
        prefix = layer_prefix(index)

        def layer(weights, spectral, embedding, layer_key):
            q, k, v = (jnp.squeeze(y, axis=-3) for y in _qkv(weights, spectral, prefix, embedding))
            attended = _self_attention(q, k, v, attention, mask)
            return _finish_layer(weights, spectral, prefix, embedding, attended, layer_key)

        if rematerialize:
            layer = jax.checkpoint(layer)
        x = layer(weights, spectral, x, keys[index + 1])
    return normalize(weights, TFORMER + ".norm.norm", x)


def init_cache(worlds, length, *, dtype=jnp.float32, encoder="transformer"):
    if encoder == "mlp":
        return None
    shape = (worlds, length, HEADS, WIDTH // HEADS)
    return tuple((jnp.zeros(shape, dtype), jnp.zeros(shape, dtype)) for _ in range(LAYERS))


def _prefix_attention(query, keys, values, position):
    capacity = keys.shape[1]
    lengths = tuple(i for i in (32, 64, 128, 256, 512, 1024, 1536) if i < capacity) + (capacity,)

    def branch(limit):
        def compute():
            k = keys[:, :limit].astype(query.dtype)
            v = values[:, :limit].astype(query.dtype)
            logits = jnp.einsum("bhd,bthd->bht", query, k) * ((WIDTH // HEADS) ** -0.5)
            weights = jax.nn.softmax(jnp.where(jnp.arange(limit) <= position, logits, -jnp.inf))
            return jnp.einsum("bht,bthd->bhd", weights, v)

        return compute

    choice = sum((position >= bound).astype(jnp.int32) for bound in lengths[:-1])
    return jax.lax.switch(choice, tuple(map(branch, lengths)))


def cached_sequence(weights, spectral, norm, features, cache, position):
    """Encode one observation after adding its key and value to the trial history."""
    if cache is None:
        return feedforward(weights, norm, features), None
    x = linear(weights, TFORMER + ".inp", timestep(weights, norm, features))
    x = x + _positional(position.astype(jnp.float32))
    updated = []
    for index, (keys, values) in enumerate(cache):
        prefix = layer_prefix(index)
        query, key, value = (jnp.squeeze(y, axis=-3) for y in _qkv(weights, spectral, prefix, x))
        keys = jax.lax.dynamic_update_slice(keys, key[:, None].astype(keys.dtype), (0, position, 0, 0))
        values = jax.lax.dynamic_update_slice(values, value[:, None].astype(values.dtype), (0, position, 0, 0))
        x = _finish_layer(weights, spectral, prefix, x, _prefix_attention(query, keys, values, position), None)
        updated.append((keys, values))
    return normalize(weights, TFORMER + ".norm.norm", x), tuple(updated)


def actor_distribution(weights, prefix, features, *, primary=False, activation=jax.nn.leaky_relu):
    prefix = prefix + ".base"
    x = activation(linear(weights, prefix + ".in_layer", features))
    x = activation(linear(weights, prefix + ".layers.0", x))
    out = prefix + ".out_layer"
    if primary:
        width = weights[out + ".bias"].size // len(GAMMAS)
        x = x @ weights[out + ".weight"][-width:].T + weights[out + ".bias"][-width:]
    else:
        x = linear(weights, out, x)
        x = x.reshape((*x.shape[:-1], len(GAMMAS), -1))
    mean, raw_std = jnp.split(x, 2, axis=-1)
    return mean, -5.0 + 3.5 * (jnp.tanh(raw_std) + 1.0)


def tanh_sample(distribution, key):
    mean, log_std = distribution
    noise = draw_rows(key, mean.shape, lambda k, s: jax.random.normal(k, s, dtype=mean.dtype))
    return jnp.tanh(mean + jnp.exp(log_std) * noise)


def log_prob(distribution, actions):
    mean, log_std = distribution
    value = jnp.arctanh(jnp.clip(actions, -0.99, 0.99))
    normal = -0.5 * ((value - mean) * jnp.exp(-log_std)) ** 2 - log_std - 0.5 * math.log(2 * math.pi)
    jacobian = 2 * (math.log(2.0) - value - jax.nn.softplus(-2 * value))
    return (normal - jacobian).sum(axis=-1)


def _critic(weights, h, actions, discount_input):
    first, first_bias, mid, mid_bias, out, out_bias = weights
    dimension = h.shape[-1]
    state = jnp.einsum("btd,cdw->btcw", h, first[:, :dimension])
    # Split the first linear layer to avoid repeating h across the seven discounts.
    action = jnp.einsum("btga,caw->btcgw", actions.clip(-0.999, 0.999), first[:, dimension + 1:])
    discount = jnp.einsum("g,cw->cgw", discount_input, first[:, dimension])
    x = jax.nn.leaky_relu(state[..., None, :] + action + discount + first_bias[..., None, :])
    x = jax.nn.leaky_relu(jnp.einsum("btcgw,cwo->btcgo", x, mid) + mid_bias[..., None, :])
    return (jnp.einsum("btcgw,cwo->btcgo", x, out) + out_bias[..., None, :])[..., 0]


_critic_remat = jax.checkpoint(_critic)
_critic_saved_matmuls = jax.checkpoint(_critic, policy=jax.checkpoint_policies.dots_saveable)


def critic(weights, name, features, actions, *, save_matmuls=False, packing=None):
    names = ("inp_layer.weight", "inp_layer.bias", "core_layers.0.weight", "core_layers.0.bias",
             "output_layer.weight", "output_layer.bias")
    discount_input = jnp.log1p(1 / (1 - gammas()))
    compute = _critic_saved_matmuls if save_matmuls else _critic_remat
    params = tuple(weights[name + ".net." + key] for key in names)
    if packing is not None:
        return packing.critic(compute, params, features, actions, discount_input)
    return compute(params, features, actions, discount_input)


def copy_prefixes(weights, prefixes, destination):
    return {
        dest + key[len(source):]: value
        for (source, dest) in zip(prefixes, destination, strict=True)
        for key, value in weights.items()
        if key.startswith(source)
    }


def initial_weights(key, input_size, action_size, *, encoder="transformer", context_size=0,
                    head_input_size=None, head_width=None):
    """Initialize released model shapes. Warm starts copy all pretrained tensors exactly."""
    params, spectral = {}, {}
    keys = (jax.random.fold_in(key, index) for index in count())

    def dense(name, d_in, d_out, *, bias=True, reparam=False):
        bound = 1 / math.sqrt(d_in)
        dim = (d_out, d_in)
        params[name + ".weight"] = jax.random.uniform(next(keys), dim, minval=-bound, maxval=bound)
        if bias:
            params[name + ".bias"] = jax.random.uniform(next(keys), (d_out,), minval=-bound, maxval=bound)
        if reparam:
            params[name + ".gamma"] = jnp.ones((1,), dtype=jnp.float32)
            spectral[name + ".v"] = _unit(jax.random.normal(next(keys), (d_in,)))

    def normalization(name, width):
        params[name + ".weight"] = jnp.ones(width, dtype=jnp.float32)
        params[name + ".bias"] = jnp.zeros(width, dtype=jnp.float32)

    def mlp(prefix, d_in, hidden, d_out):
        dense(prefix + ".in_layer", d_in, hidden)
        dense(prefix + ".layers.0", hidden, hidden)
        dense(prefix + ".out_layer", hidden, d_out)

    mlp("tstep_encoder.base", input_size, TSTEP_WIDTH, WIDTH)
    normalization("tstep_encoder.out_norm.norm", WIDTH)
    if encoder == "mlp":
        dense("traj_encoder.traj_emb", WIDTH, WIDTH)
        for index in range(LAYERS):
            prefix = f"traj_encoder.traj_blocks.{index}"
            dense(prefix + ".ff1", WIDTH, FF_WIDTH)
            dense(prefix + ".ff2", FF_WIDTH, WIDTH)
        dense("traj_encoder.traj_last", WIDTH, WIDTH)
        normalization("traj_encoder.norm.norm", WIDTH)
    else:
        dense(TFORMER + ".inp", WIDTH, WIDTH)
        for index in range(LAYERS):
            prefix = layer_prefix(index)
            attn = prefix + ".attention_layer"
            params[attn + ".head_scaler"] = jnp.ones((1, 1, HEADS, 1), dtype=jnp.float32)
            dense(attn + ".qkv_projection", WIDTH, 3 * WIDTH, bias=False, reparam=True)
            dense(attn + ".out_projection", WIDTH, WIDTH, reparam=True)
            dense(prefix + ".ff1", WIDTH, FF_WIDTH, reparam=True)
            dense(prefix + ".ff2", FF_WIDTH, WIDTH, reparam=True)
            for layer, width in enumerate((WIDTH, WIDTH, WIDTH, FF_WIDTH), start=1):
                normalization(prefix + f".norm{layer}.norm", width)
        normalization(TFORMER + ".norm.norm", WIDTH)
        spectral = advance_spectral(params, spectral)
        for _ in range(7):
            spectral = advance_spectral(params, spectral)
    if head_input_size is None:
        head_input_size = WIDTH + context_size
    if head_width is None:
        head_width = WIDTH
    for prefix in ("critics.net.", "cost_critics.net."):
        width = head_input_size + action_size + 1
        for name, d_in, d_out in (("inp_layer", width, head_width), ("core_layers.0", head_width, head_width),
                                  ("output_layer", head_width, 1)):
            bound = 1 / math.sqrt(d_in)
            params[prefix + name + ".weight"] = jax.random.uniform(
                next(keys), (CRITICS, d_in, d_out), minval=-bound, maxval=bound
            )
            params[prefix + name + ".bias"] = jax.random.uniform(
                next(keys), (1, 1, CRITICS, d_out), minval=-bound, maxval=bound
            )
    mlp("actor.base", head_input_size, head_width, len(GAMMAS) * 2 * action_size)
    return params, spectral
