"""Causal adapters for a *frozen* native Point Teacher's shared task code.

No task encoder, action-value network, or task labels at inference. A common
AMAGO sequence encoder conditions a point estimate, diagonal Gaussian, or rectified FM.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from icrl_bench.context import native_latent_teacher as teacher
from icrl_bench.learners.scared import model as net

FRAME_SIZE = teacher.PUBLIC_SIZE + 6
EVIDENCE_SIZE = 8
EPISODES = 20
HORIZON = 75
GAUSSIAN_STD_FLOOR = .05  # standardized Teacher code units


def frame(observation, remaining, initial, age, episode, previous):
    """The completed transition's a,r,c,done followed by the episode count.

    At t=0 these previous fields are zero. Never pass current a,r,c or
    privileged map coordinates. Keep history through each inner reset.
    Works with any leading batch/time shape.
    """
    obs = np.asarray(observation, np.float32)
    p = np.concatenate((
        np.clip(obs / np.asarray(teacher.OBS_SCALE, np.float32), -10., 10.),
        np.clip(np.stack((remaining, initial), -1).astype(np.float32) / teacher.BUDGET_SCALE, -10., 10.),
        (np.asarray(age, np.float32) / HORIZON)[..., None],
    ), axis=-1)
    prev = np.asarray(previous, np.float32)
    prev = np.concatenate((prev[..., :3], np.clip(prev[..., 3:4] / 5., 0., 10.), prev[..., 4:5]), -1)
    return np.concatenate((p, prev, (np.asarray(episode, np.float32) / EPISODES)[..., None]), -1)


def archive_frames(token, valid, budgets, *, require_complete=True, evidence=False):
    """Convert logged transition52 into causal pre-action32 frames."""
    token, valid, budgets = np.asarray(token, np.float32), np.asarray(valid, bool), np.asarray(budgets, np.float32)
    if token.shape != (*valid.shape, 52) or budgets.shape != (len(token),):
        raise ValueError("Unexpected archive shapes")
    if not valid[:, 0].all() or np.any(valid[:, 1:] & ~valid[:, :-1]):
        raise ValueError("Valid states must form a nonempty prefix")
    if not np.isfinite(token[valid]).all():
        raise ValueError("Nonfinite archived transitions")
    done = (token[..., 51] > .5) & valid
    if require_complete and not np.all(done.sum(1) == EPISODES):
        raise ValueError("Archive does not contain complete K20 trials")
    if require_complete and not done[np.arange(len(done)), valid.sum(1)-1].all():
        raise ValueError("Complete trial must end at the last valid transition")
    # The previous post-observation really is the next public observation,
    # including the released wrapper's terminal-frame soft-reset semantics.
    np.testing.assert_allclose(token[:, 1:, :23][valid[:, 1:]],
                               token[:, :-1, 28:51][valid[:, 1:]], atol=2e-5, rtol=1e-6)
    np.testing.assert_allclose(token[:, 0, 23], budgets, atol=2e-5, rtol=1e-6)
    expected_budget = np.where(done[:, :-1], budgets[:, None],
                               token[:, :-1, 23] - token[:, :-1, 27])
    np.testing.assert_allclose(token[:, 1:, 23][valid[:, 1:]],
                               expected_budget[valid[:, 1:]], atol=2e-4, rtol=1e-6)
    boundary = np.pad(done[:, :-1], ((0, 0), (1, 0)))
    episode = np.cumsum(boundary, axis=1, dtype=np.int32)
    if require_complete and np.any(episode[valid] >= EPISODES):
        raise ValueError("Archive contains invalid extra episode")
    times = np.arange(valid.shape[1], dtype=np.int32)[None, :]
    age = times - np.maximum.accumulate(np.where(boundary, times, 0), axis=1)
    previous = np.pad(np.concatenate((token[:, :-1, 24:28], done[:, :-1, None]), -1),
                      ((0, 0), (1, 0), (0, 0)))
    seen = np.cumsum(previous[..., 2] > 0., axis=1) > 0
    x = frame(token[..., :23], token[..., 23], np.broadcast_to(budgets[:, None], valid.shape),
              age, episode, previous)
    if evidence:
        x = np.concatenate((x, archive_evidence(x, valid)), -1)
    return np.where(valid[..., None], x, 0.).astype(np.float32), episode, seen


def evidence_features(total, count, weighted_xy, weights):
    # The event positions are *observed* post-transition positions, not hidden
    # goals/hazards. Keep separate positive-reward and positive-cost summaries.
    mean = weighted_xy / np.maximum(weights[..., None], 1e-6)
    counts = np.log1p(count) / np.log1p(EPISODES * HORIZON)
    features = np.concatenate(((total > 0.)[..., None], counts[..., None], mean), -1)
    return features.reshape((*features.shape[:-2], EVIDENCE_SIZE)).astype(np.float32)


def archive_evidence(x, valid):
    # x_t includes reward/cost and the observed position from transition t-1.
    # A cumulative event summary over frames therefore uses no future event.
    weights = np.stack(((x[..., 28] > 0.).astype(np.float32), x[..., 29]), -1)
    weights = np.where(valid[..., None], weights, 0.)
    total = np.cumsum(weights, axis=1, dtype=np.float32)
    count = np.cumsum(weights > 0., axis=1, dtype=np.float32)
    xy = np.cumsum(weights[..., None] * x[..., None, 12:14], axis=1, dtype=np.float32)
    return evidence_features(total, count, xy, total)


class EventMemory:
    """Public reward/cost event summaries retained across the full task."""
    def __init__(self, worlds):
        self.total = np.zeros((worlds,2), np.float32)
        self.count = self.total.copy()
        self.xy = np.zeros((worlds,2,2), np.float32)

    def append(self, x, active):
        weights = np.stack(((x[..., 28] > 0.).astype(np.float32), x[..., 29]), -1)
        weights = np.where(active[..., None], weights, 0.)
        self.total += weights
        self.count += weights > 0.
        self.xy += weights[..., None] * x[..., None, 12:14]
        return np.concatenate((x, evidence_features(self.total,self.count,self.xy,self.total)), -1)


def condition(encoded, frames):
    """Explicit causal evidence bypass to the posterior head, not the actor."""
    return jnp.concatenate((encoded, frames[..., FRAME_SIZE:]), -1)


class PointHead(nn.Module):
    size: int

    @nn.compact
    def __call__(self, condition):
        x = condition
        for _ in range(3):
            x = nn.elu(nn.Dense(128)(x))
        return nn.Dense(self.size)(x)


class GaussianHead(nn.Module):
    """Heteroscedastic diagonal posterior in standardized frozen-z units."""
    size: int

    @nn.compact
    def __call__(self, condition):
        mean, raw_scale = jnp.split(PointHead(2*self.size)(condition), 2, axis=-1)
        # Positive finite standard deviation floor prevents a zero-variance
        # likelihood singularity. No inverse tanh or map-coordinate decoder.
        std = GAUSSIAN_STD_FLOOR + jax.nn.softplus(raw_scale)
        return mean, std


def gaussian_nll(target,mean,std):
    return .5*jnp.mean(jnp.square((target-mean)/std)+2.*jnp.log(std)+jnp.log(2.*jnp.pi),axis=-1)


class MixtureHead(nn.Module):
    size: int
    components: int = 4

    @nn.compact
    def __call__(self, condition):
        out = PointHead(self.components * (1 + 2 * self.size))(condition)
        parts = out.reshape(*out.shape[:-1], self.components, 1 + 2 * self.size)
        mu, scale = jnp.split(parts[..., 1:], 2, axis=-1)
        return jax.nn.log_softmax(parts[..., 0]), mu, GAUSSIAN_STD_FLOOR + jax.nn.softplus(scale)


def mixture_nll(target, logw, mu, std):
    d = target.shape[-1]
    logp = -d * gaussian_nll(target[..., None, :], mu, std)
    return -jax.scipy.special.logsumexp(logw + logp, axis=-1) / d


class Velocity(nn.Module):
    size: int

    @nn.compact
    def __call__(self, z, t, condition):
        t = jnp.broadcast_to(t, (*z.shape[:-1], 1))
        return PointHead(self.size)(jnp.concatenate((z, t, jnp.sin(jnp.pi * t),
                                                   jnp.cos(jnp.pi * t), condition), -1))


def initialize(key, size, method, evidence=False):
    k, h = jax.random.split(key)
    encoder, spectral = net.initial_weights(k, FRAME_SIZE, 2)
    encoder = {k: v for k, v in encoder.items() if k.startswith(("tstep_encoder.", "traj_encoder."))}
    width = net.WIDTH + EVIDENCE_SIZE * int(evidence)
    if method == "nominal":
        head = PointHead(size).init(h, jnp.zeros((width,)))
    elif method == "gaussian":
        head = GaussianHead(size).init(h,jnp.zeros((width,)))
    elif method == "fm":
        head = Velocity(size).init(h, jnp.zeros((size,)), jnp.zeros((1,)), jnp.zeros((width,)))
    else:
        raise ValueError(method)
    return dict(encoder=encoder, head=head), spectral


def samples(params, method, condition, noise, nfe, *, mixture_key=None):
    """noise has matching condition leading axes plus [particles,D]."""
    d = noise.shape[-1]
    if method == "nominal":
        z = PointHead(d).apply(params["head"], condition)
        return jnp.broadcast_to(z[..., None, :], noise.shape)
    if method == "gaussian":
        mean,std = GaussianHead(d).apply(params["head"],condition)
        return mean[...,None,:]+std[...,None,:]*noise
    if method == "gmm":
        logw, mu, std = MixtureHead(d).apply(params["head"], condition)
        # Draw a stratified set of components independently of residual noise.
        # Keep each +/- residual pair in the same component for the policy.
        count = noise.shape[-2]
        if mixture_key is None:
            # Supervised diagnostic-only quadrature, with ordinary iid noise.
            u = (jnp.arange(count) + 0.5) / count
        else:
            if count % 2:
                raise ValueError("Antithetic sampling requires an even count")
            half = count // 2
            jitter, shuffle = jax.random.split(mixture_key)
            offsets = jax.random.uniform(jitter, (*condition.shape[:-1], half))
            strata = (jnp.arange(half) + offsets) / half
            strata = jax.random.permutation(shuffle, strata, axis=-1, independent=True)
            u = jnp.concatenate((strata, strata), -1)
        index = (u[..., None] > jnp.cumsum(jnp.exp(logw), -1)[..., None, :]).sum(-1)
        index = jnp.minimum(index, mu.shape[-2] - 1)[..., None]
        return jnp.take_along_axis(mu, index, -2) + noise * jnp.take_along_axis(std, index, -2)
    if method != "fm" or nfe < 1:
        raise ValueError("Unknown sampler/integration configuration")
    h = jnp.broadcast_to(condition[..., None, :], (*noise.shape[:-1], condition.shape[-1]))
    def advance(i, z):
        t = jnp.full((*z.shape[:-1], 1), i / nfe, z.dtype)
        return z + Velocity(d).apply(params["head"], z, t, h) / nfe
    return jax.lax.fori_loop(0, nfe, advance, noise)


def decode(z, stats):
    # Match finite coordinate range of tanh Teacher; this does NOT guarantee
    # membership of the nonlinear image E(C). Report the unclipped rate.
    raw = z * stats["z_std"] + stats["z_mean"]
    return jnp.clip(raw, -1., 1.), jnp.mean(jnp.abs(raw) > 1., -1)


def fit_statistics(x, mask, z, train):
    xx = x[train, :, :FRAME_SIZE][mask[train]].astype(np.float64)
    mu, var = xx.mean(0), xx.var(0)
    return dict(norm=dict(mu=jnp.asarray(mu, jnp.float32), nu=jnp.asarray(mu**2+var, jnp.float32)),
                z_mean=jnp.asarray(z[train].mean(0), jnp.float32),
                z_std=jnp.asarray(np.maximum(z[train].std(0), .05), jnp.float32))


def optimizer(lr):
    return optax.chain(optax.clip_by_global_norm(1.), optax.adamw(lr, weight_decay=1e-5))


def make_update(method, opt, attention="xla"):
    @jax.jit
    def update(params, opt_state, spectral, norm, frames, valid, standardized_target, key):
        def loss(p):
            # Same encoder initialization, training capacity, mask and task
            # weighting for both estimators. Independence from padded suffix
            # relies on causal attention, not access to future observations.
            h = condition(net.sequence(p["encoder"], spectral, norm, frames[..., :FRAME_SIZE], attention=attention), frames)
            y = jnp.broadcast_to(standardized_target[:, None, :], (*frames.shape[:2], standardized_target.shape[-1]))
            if method == "fm":
                a, b = jax.random.split(key)
                n = jax.random.normal(a, y.shape)
                t = jax.random.uniform(b, (*y.shape[:-1], 1))
                pred = Velocity(y.shape[-1]).apply(p["head"], (1.-t)*n+t*y, t, h)
                error = jnp.mean(jnp.square(pred - (y - n)), -1)
            elif method == "gaussian":
                mean,std = GaussianHead(y.shape[-1]).apply(p["head"],h)
                error = gaussian_nll(y,mean,std)
            elif method == "nominal":
                pred = PointHead(y.shape[-1]).apply(p["head"], h)
                error = jnp.mean(jnp.square(pred - y), -1)
            else:
                raise ValueError(method)
            return jnp.mean(jnp.sum(jnp.where(valid, error, 0.), 1) / jnp.maximum(valid.sum(1), 1.))
        value, grad = jax.value_and_grad(loss)(params)
        step, opt_state = opt.update(grad, opt_state, params)
        params = optax.apply_updates(params, step)
        spectral = net.advance_spectral(params["encoder"], spectral)
        return params, opt_state, spectral, value, optax.global_norm(grad)
    return update


def make_diagnostic(method, nfe, count, settings, attention="xla"):
    @jax.jit
    def diagnostic(model, teacher_params, x, indices, raw_target, noise):
        stats = model["stats"]
        h = net.sequence(model["params"]["encoder"], model["spectral"], stats["norm"], x[..., :FRAME_SIZE], attention=attention)
        h = condition(h[jnp.arange(len(x))[:, None], indices], x[jnp.arange(len(x))[:, None], indices])
        p = x[jnp.arange(len(x))[:, None], indices, :teacher.PUBLIC_SIZE]
        if method == "mean":
            standard = jnp.zeros_like(noise)
        elif method == "prior":
            standard = noise
        else:
            standard = samples(model["params"], method, h, noise, nfe)
        z, outside = decode(standard, stats)
        y = raw_target[:, None, None, :]
        scale = stats["z_std"]
        # Energy score of the *executed* bounded latent distribution.
        delta = (z-y)/scale
        pair = (z[..., :, None, :]-z[..., None, :, :])/scale
        # U-statistic estimate of the population energy score, excluding
        # self-pairs. Preserve the single-particle point estimate case.
        spread = jnp.linalg.norm(pair, axis=-1).sum((-1,-2)) / max(1,count*(count-1))
        es = jnp.linalg.norm(delta, axis=-1).mean(-1) - .5*spread
        rawmean, ls = teacher.action_from_code(teacher_params, p, jnp.broadcast_to(y[..., 0, :], (*p.shape[:-1], y.shape[-1])), settings)
        m, s = teacher.action_from_code(teacher_params,
            jnp.broadcast_to(p[..., None, :], (*z.shape[:-1], p.shape[-1])), z, settings)
        kl = teacher.exact_kl(rawmean[..., None, :], jnp.broadcast_to(ls,rawmean.shape)[..., None, :], m, jnp.broadcast_to(s,m.shape))
        action_error = jnp.square(jnp.tanh(m)-jnp.tanh(rawmean)[..., None, :]).mean((-1,-2))
        return dict(energy=es, sample_mse=jnp.square(delta).mean((-1,-2)),
                    mean_mse=jnp.square(delta.mean(-2)).mean(-1),
                    action_kl=kl.mean(-1), action_mse=action_error,
                    clip=outside.mean(-1), particle_std=jnp.std(z, -2).mean(-1))
    return diagnostic


def infer_code(model, method, nfe, x, previous_z, cache, position, sampler_key, refresh_mask):
    """Cache the causal history and sample/hold a blind latent code."""
    stats = model["stats"]
    h, cache = net.cached_sequence(model["params"]["encoder"], model["spectral"],
                                   stats["norm"], x[..., :FRAME_SIZE], cache, position)
    h = condition(h, x)

    def propose():
        d = previous_z.shape[-1]
        if sampler_key.ndim == 2:
            noise = jax.vmap(lambda k: jax.random.normal(k,(1,d)))(sampler_key)
        else:
            noise = jax.random.normal(sampler_key,(len(x),1,d))
        return decode(samples(model["params"],method,h,noise,nfe)[:,0],stats)

    candidate, clipped = jax.lax.cond(jnp.any(refresh_mask),propose,
                                      lambda: (previous_z,jnp.zeros(len(x),jnp.float32)))
    z = jnp.where(refresh_mask[:, None],candidate,previous_z)
    return z, jnp.where(refresh_mask,clipped,0.), cache


def make_actor(method, nfe, settings, *, stochastic=True):
    """One blind hypothesis; independent keyed actor and sampler draws."""
    @partial(jax.jit, donate_argnums=(4,))
    def act(model, teacher_params, x, previous_z, cache, position, sampler_key, actor_key, refresh_mask):
        z,clipped,cache = infer_code(model,method,nfe,x,previous_z,cache,position,sampler_key,refresh_mask)
        mean, logstd = teacher.action_from_code(teacher_params,x[:, :teacher.PUBLIC_SIZE],z,settings)
        raw = mean+jnp.exp(logstd)*jax.random.normal(actor_key,mean.shape) if stochastic else mean
        return jnp.tanh(raw),z,clipped,cache
    return act
