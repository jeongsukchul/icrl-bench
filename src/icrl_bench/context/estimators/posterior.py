"""Supervised posterior heads and held-out diagnostics on frozen Teacher codes."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from icrl_bench.context.estimators.alignment import history_alignment
from icrl_bench.context.estimators.native_direct_z import (
    GaussianHead,
    MixtureHead,
    PointHead,
    Velocity,
    decode,
    gaussian_nll,
    mixture_nll,
    samples,
)
from icrl_bench.learners.scared import model as net

ADAPTERS = ("rma", "rma_event", "gaussian", "fm")


def sampler_method(method):
    return "nominal" if method in ("rma", "rma_event") else method


def init_adapter(protocol, settings, rng, method):
    k, h = jax.random.split(rng)
    en, sp = net.initial_weights(k, protocol.frame_size, protocol.action)
    en = {n: v for n, v in en.items() if n.startswith(("tstep_encoder.", "traj_encoder."))}
    d = settings.code_size
    width = net.WIDTH + (protocol.evidence_size if method != "rma" else 0)
    x = jnp.zeros(width)
    if method in ("rma", "rma_event"):
        head = PointHead(d).init(h, x)
    elif method == "gmm":
        head = MixtureHead(d).init(h, x)
    elif method == "gaussian":
        head = GaussianHead(d).init(h, x)
    elif method == "fm":
        head = Velocity(d).init(h, jnp.zeros(d), jnp.zeros(1), x)
    else:
        raise ValueError(method)
    return dict(
        params=dict(encoder=en, head=head),
        spectral=sp,
        stats=dict(
            norm=dict(mu=jnp.zeros(protocol.frame_size), nu=jnp.ones(protocol.frame_size)),
            z_mean=jnp.zeros(d),
            z_std=jnp.ones(d),
        ),
    )


def fit_statistics(frames, valid, z):
    # Accumulate in chunks; avoid an enormous double-precision boolean gather
    # for Humanoid. Only the training split is supplied.
    n = 0
    sx = np.zeros(frames.shape[-1], np.float64)
    ss = sx.copy()
    for i in range(0, len(frames), 16):
        x = frames[i : i + 16][valid[i : i + 16]].astype(np.float64)
        n += len(x)
        sx += x.sum(0)
        ss += np.square(x).sum(0)
    if n == 0:
        raise ValueError("Empty training history")
    return dict(
        norm=dict(mu=jnp.asarray(sx / n, jnp.float32), nu=jnp.asarray(ss / n, jnp.float32)),
        z_mean=jnp.asarray(z.mean(0), jnp.float32),
        z_std=jnp.asarray(np.maximum(z.std(0), 0.05), jnp.float32),
    )


def condition(method, hidden, evidence):
    return hidden if method == "rma" else jnp.concatenate((hidden, evidence), -1)


def adapter_update(method, optimizer, attention, *, rematerialize=True, metric=None, alignment=None):
    @jax.jit
    def update(model, state, x, evidence, valid, z, rng, teacher_labels=None):
        def loss(p):
            hidden = net.sequence(
                p["encoder"],
                model["spectral"],
                model["stats"]["norm"],
                x,
                attention=attention,
                rematerialize=rematerialize,
            )
            h = condition(method, hidden, evidence)
            target = (z - model["stats"]["z_mean"]) / model["stats"]["z_std"]
            y = jnp.broadcast_to(target[:, None, :], (*x.shape[:2], target.shape[-1]))
            d = y.shape[-1]
            if method == "fm":
                a, b = jax.random.split(rng)
                noise = jax.random.normal(a, y.shape)
                t = jax.random.uniform(b, (*y.shape[:-1], 1))
                residual = Velocity(d).apply(p["head"], (1 - t) * noise + t * y, t, h) - (y - noise)
                error = (
                    jnp.square(residual).mean(-1)
                    if metric is None
                    else ((residual @ metric) * residual).mean(-1)
                )
            elif method == "gmm":
                error = mixture_nll(y, *MixtureHead(d).apply(p["head"], h))
            elif method == "gaussian":
                mean, std = GaussianHead(d).apply(p["head"], h)
                error = gaussian_nll(y, mean, std)
            else:
                error = jnp.square(PointHead(d).apply(p["head"], h) - y).mean(-1)
            main = (jnp.where(valid, error, 0.0).sum(1) / jnp.maximum(valid.sum(1), 1)).mean()
            if alignment is None:
                return main
            aux, stats = history_alignment(
                hidden @ p["alignment"], teacher_labels, valid,
                kind=alignment["kind"], temperature=alignment["temperature"],
            )
            total = main + alignment["weight"] * aux
            return total, dict(main_loss=main, auxiliary_loss=aux, **stats)

        if alignment is None:
            value, g = jax.value_and_grad(loss)(model["params"])
        else:
            (total, stats), g = jax.value_and_grad(loss, has_aux=True)(model["params"])
            norm = optax.global_norm(g)
            value = dict(loss=total, grad_norm=norm, clip_rate=(norm > 1.).astype(jnp.float32), **stats)
        change, state = optimizer.update(g, state, model["params"])
        p = optax.apply_updates(model["params"], change)
        return (
            dict(model, params=p, spectral=net.advance_spectral(p["encoder"], model["spectral"])),
            state,
            value,
        )

    return update


def adapter_diagnostic(method, attention, nfe):
    @jax.jit
    def measure(model, x, evidence, z, indices, noise):
        h = net.sequence(
            model["params"]["encoder"], model["spectral"], model["stats"]["norm"], x, attention=attention
        )
        h = condition(method, h, evidence)[jnp.arange(len(x))[:, None], indices]
        standard = samples(model["params"], sampler_method(method), h, noise, nfe)
        pred, clipped = decode(standard, model["stats"])
        scale = model["stats"]["z_std"]
        diff = (pred - z[:, None, None, :]) / scale
        n = noise.shape[-2]
        pair = jnp.linalg.norm((pred[..., :, None, :] - pred[..., None, :, :]) / scale, axis=-1)
        energy = jnp.linalg.norm(diff, axis=-1).mean(-1) - 0.5 * pair.sum((-1, -2)) / max(n * (n - 1), 1)
        return dict(
            energy=energy.mean(),
            mean_mse=jnp.square(diff.mean(-2)).mean(),
            sample_mse=jnp.square(diff).mean(),
            clip=clipped.mean(),
            particle_std=jnp.std(pred, -2).mean(),
        )

    return measure
