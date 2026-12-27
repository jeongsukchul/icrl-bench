"""Fit observable forward dynamics and score short trajectories of latent particles."""

import json
import time
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax.serialization import to_bytes

from icrl_bench.adaptation.functional import encode
from icrl_bench.artifacts import durable_bytes, log, restored, result, sha
from icrl_bench.flow.adjoint import project_box
from icrl_bench.rma.context import project_simplex
from icrl_bench.rma.models import CURRENT, FRAME, LATENT, PAIR

MOTION_FIELDS = ("body_vx", "body_vy", "yaw_rate", "mean_wheel_speed")
MOTION_DIM = len(MOTION_FIELDS)
PAST_PAIRS = 3
HIDDEN = (128, 128, 128)


def observed_motion(frame):
    return frame[..., jnp.array([0, 1, 4, 6])]


def observable_features(history, current, action):
    recent = history[..., -PAST_PAIRS:, :]
    pairs = jnp.concatenate([observed_motion(recent), recent[..., FRAME:]], axis=-1)
    return jnp.concatenate(
        [pairs.reshape(pairs.shape[:-2] + (-1,)), observed_motion(current), action], axis=-1
    )


class ForwardDynamics(nn.Module):
    hidden: tuple = HIDDEN

    @nn.compact
    def __call__(self, features):
        x = features
        for width in self.hidden:
            x = nn.elu(nn.Dense(width)(x))
        return nn.Dense(MOTION_DIM + LATENT, kernel_init=nn.initializers.zeros_init())(x)


class Predictor(NamedTuple):
    model: ForwardDynamics
    weights: dict
    mean: jax.Array
    scale: jax.Array
    delta_scale: jax.Array
    residual_scale: jax.Array
    simnorm_dim: int | None
    bounded_context: bool = True

    def deltas(self, observable, latents):
        observable = jnp.broadcast_to(observable, latents.shape[:-1] + (observable.shape[-1],))
        x = jnp.concatenate([observable, latents], axis=-1)
        return self.model.apply(self.weights, (x - self.mean) / self.scale) * self.delta_scale

    def predict(self, history, current, action, latents):
        delta = self.deltas(observable_features(history, current, action), latents)
        z = latents + delta[..., MOTION_DIM:]
        if self.simnorm_dim is not None:
            z = project_simplex(z, self.simnorm_dim)
        elif self.bounded_context:
            z = project_box(z)
        return observed_motion(current) + delta[..., :MOTION_DIM], z


class Particles(NamedTuple):
    latents: jax.Array
    predicted_motion: jax.Array
    error_sum: jax.Array


def motion_energy(prediction, observed, scale):
    return 0.5 * jnp.square((prediction - observed) / scale).sum(-1)


def history_energy(predictor, history, current, latents, lookback, observed_steps):
    """Score each candidate as a shared local context for completed transitions."""
    history = history[-(lookback + PAST_PAIRS) :]
    steps = jnp.arange(lookback)
    inputs = history[steps[:, None] + jnp.arange(PAST_PAIRS)]
    frames, actions = history[PAST_PAIRS:, :FRAME], history[PAST_PAIRS:, FRAME:]
    next_frames = jnp.concatenate([frames[1:], current[None, :FRAME]], axis=0)
    predictions, _ = jax.vmap(predictor.predict, in_axes=(0, 0, 0, None))(inputs, frames, actions, latents)
    errors = motion_energy(predictions, observed_motion(next_frames)[:, None, :], predictor.residual_scale)
    valid = steps >= lookback - observed_steps
    return jnp.where(valid[:, None], errors, 0.0).sum(0) / jnp.maximum(valid.sum(), 1)


HISTORY_DIAGNOSTICS = (
    "history_min_energy",
    "history_candidate_mean_energy",
    "history_gap_to_second",
    "next_observation_selected_energy",
    "next_observation_candidate_mean_energy",
)


def score_particles(predictor, particles, current, window_count, key, inverse_temperature):
    """Sample a propagated latent using completed observation/action pairs only."""
    cumulative = particles.error_sum + motion_energy(
        particles.predicted_motion, observed_motion(current), predictor.residual_scale
    )
    energy = cumulative / window_count
    logits = -inverse_temperature * (energy - energy.min())
    probabilities = jax.nn.softmax(logits)
    gumbel = jax.random.gumbel(key, logits.shape)
    index = jnp.argmax(gumbel + logits)
    uniform_index = jnp.argmax(gumbel)
    diagnostics = jnp.stack(
        [
            1 / jnp.square(probabilities).sum(),
            jnp.ptp(energy),
            (probabilities * energy).sum(),
            energy.mean(),
            (index != uniform_index).astype(energy.dtype),
        ]
    )
    return particles.latents[index], cumulative, diagnostics


DIAGNOSTIC_NAMES = (
    "effective_particles",
    "mean_energy_range",
    "mean_sampling_energy",
    "mean_uniform_energy",
    "fraction_draw_changed_from_uniform_at_same_history",
)


def fit(data, output, params, seed, *, updates=16384, batch_size=256):
    """Learn normalized motion and latent residuals from Uniform ID worlds only."""
    data, output = Path(data), Path(output)
    receipt = json.loads((data / "result.json").read_text())
    if (
        not receipt["records_dynamics_transitions"]
        or not receipt["world_split"]
        or receipt["OOD_used_for_training"]
        or receipt["physical_training_distribution"] != "Uniform ID box"
        or sha(data / "pairs.npz") != receipt["data_sha256"]
    ):
        raise ValueError("Dynamics training requires verified Uniform ID transitions")
    bounded_context = receipt.get("bounded_context", True)
    if params.get("bounded_context", True) != bounded_context:
        raise ValueError("Dynamics data and encoder disagree on latent bounds")
    history_length = receipt["history_length"]
    if history_length < PAST_PAIRS:
        raise ValueError(f"Dynamics requires {PAST_PAIRS} past observation/action pairs")
    chunk_size = min(updates, 512)
    if updates < 1 or updates % chunk_size:
        raise ValueError("Dynamics updates must be positive and divisible by the chunk size")
    with np.load(data / "pairs.npz", allow_pickle=False) as arrays:
        condition, world, held = arrays["condition"], arrays["world"], arrays["validation"]
        valid, z, z_next = arrays["valid_transition"], arrays["target_z"], arrays["next_z"]
        action, next_frame, physical = arrays["action"], arrays["next_frame"], arrays["c"]
    history_width = history_length * PAIR
    history = jnp.asarray(condition[:, :history_width].reshape(-1, history_length, PAIR))
    current = jnp.asarray(condition[:, history_width : history_width + CURRENT])
    obs = observable_features(history, current, action)
    motion_delta = observed_motion(next_frame) - observed_motion(current)
    deltas = jnp.concatenate([motion_delta, z_next - z], axis=-1)
    features = jnp.concatenate([obs, z], axis=-1)

    # Three disjoint world sets. Calibration chooses the checkpoint and fixes
    # the likelihood scale. The test set is used once for diagnostics.
    train = valid & ~held
    calibration = valid & held & (world % 8 == 0)
    test = valid & held & ~calibration
    if not all(split.any() for split in (train, calibration, test)):
        raise ValueError("All dynamics splits must contain valid transitions")
    mean = features[train].mean(0)
    scale = jnp.maximum(features[train].std(0), 1e-3)
    delta_scale = jnp.maximum(deltas[train].std(0), 1e-5)
    inputs, labels = (features - mean) / scale, deltas / delta_scale
    x, y = inputs[train], labels[train]
    xc, yc = inputs[calibration], labels[calibration]
    model = ForwardDynamics()
    weights = model.init(jax.random.PRNGKey(seed), x[:1])
    tx = optax.chain(optax.clip_by_global_norm(10), optax.adam(3e-4))
    optimizer = tx.init(weights)
    output.mkdir(parents=True, exist_ok=False)

    def loss(p, features, targets):
        error = jnp.square(model.apply(p, features) - targets)
        return 0.5 * (error[..., :MOTION_DIM].mean() + error[..., MOTION_DIM:].mean())

    @jax.jit
    def chunk(p, opt, start):
        def step(carry, n):
            p, opt = carry
            ids = jax.random.randint(
                jax.random.fold_in(jax.random.PRNGKey(seed + 1), n), (batch_size,), 0, len(x)
            )
            value, grad = jax.value_and_grad(loss)(p, x[ids], y[ids])
            update, opt = tx.update(grad, opt, p)
            return (optax.apply_updates(p, update), opt), value

        return jax.lax.scan(step, (p, opt), start + jnp.arange(chunk_size))

    validate = jax.jit(partial(loss, features=xc, targets=yc))
    started = time.perf_counter()
    best, best_loss, best_step = weights, float(validate(weights)), 0
    for start in range(0, updates, chunk_size):
        (weights, optimizer), losses = chunk(weights, optimizer, start)
        calibration_loss = float(validate(weights))
        training_loss = float(losses.mean())
        if not np.isfinite([training_loss, calibration_loss]).all():
            raise FloatingPointError("Non-finite dynamics training")
        if calibration_loss < best_loss:
            best, best_loss, best_step = weights, calibration_loss, start + chunk_size
        log(
            output,
            dict(
                update=start + chunk_size,
                training_loss=training_loss,
                calibration_loss=calibration_loss,
                selected_update=best_step,
            ),
        )

    calibration_error = (model.apply(best, xc) - yc)[:, :MOTION_DIM] * delta_scale[:MOTION_DIM]
    residual_scale = jnp.maximum(jnp.sqrt(jnp.square(calibration_error).mean(0)), 1e-5)
    predictor = Predictor(
        model, best, mean, scale, delta_scale, residual_scale, receipt["simnorm_dim"], bounded_context
    )

    @jax.jit
    def predict_test(context):
        return predictor.predict(history[test], current[test], action[test], context)

    # Vary the DR coordinates while keeping the same actual vehicle state.
    # This tests context sensitivity without swapping observable state cues.
    rng = np.random.default_rng(seed + 2)
    wrong = physical[test].copy()
    dr_width = receipt["DR_dimension"]
    wrong[:, :dr_width] = rng.permutation(wrong[:, :dr_width])
    matching_z = jnp.asarray(z[test])
    wrong_z = encode(params, jnp.asarray(wrong), simnorm_dim=predictor.simnorm_dim)
    predicted, transported = predict_test(matching_z)
    incorrect, _ = predict_test(wrong_z)
    measured = observed_motion(next_frame[test])

    def rms(values):
        return np.asarray(jnp.sqrt(jnp.square(values).mean(0))).tolist()

    true_error, wrong_error = (predicted - measured) / residual_scale, (incorrect - measured) / residual_scale
    true_energy, wrong_energy = jnp.square(true_error).mean(-1), jnp.square(wrong_error).mean(-1)
    checkpoint = output / "best.msgpack"
    durable_bytes(
        checkpoint,
        to_bytes(
            dict(weights=best, mean=mean, scale=scale, delta_scale=delta_scale, residual_scale=residual_scale)
        ),
    )
    result(
        output,
        history_pairs=PAST_PAIRS,
        motion_fields=MOTION_FIELDS,
        hidden=HIDDEN,
        simnorm_dim=predictor.simnorm_dim,
        bounded_context=bounded_context,
        selected_update=best_step,
        calibration_loss=best_loss,
        updates=updates,
        batch_size=batch_size,
        source_policy_sha256=receipt["source_policy_sha256"],
        source_recipe_sha256=receipt["source_recipe_sha256"],
        dataset_sha256=receipt["data_sha256"],
        checkpoint_sha256=sha(checkpoint),
        physical_training_distribution=receipt["physical_training_distribution"],
        OOD_used_for_training=False,
        split_rows={
            name: int(mask.sum())
            for name, mask in (("train", train), ("calibration", calibration), ("test", test))
        },
        test=dict(
            motion_RMSE=rms(predicted - measured),
            motion_persistence_RMSE=rms(observed_motion(current[test]) - measured),
            wrong_DR_motion_RMSE=rms(incorrect - measured),
            matching_DR_lower_error_fraction=float(
                jnp.mean((true_energy < wrong_energy).astype(jnp.float32))
            ),
            matching_DR_energy=float(true_energy.mean()),
            wrong_DR_energy=float(wrong_energy.mean()),
            latent_RMSE=float(jnp.sqrt(jnp.square(transported - z_next[test]).mean())),
            latent_persistence_RMSE=float(jnp.sqrt(jnp.square(matching_z - z_next[test]).mean())),
        ),
        residual_scale=np.asarray(residual_scale).tolist(),
        seconds=time.perf_counter() - started,
    )


def load(folder, policy_sha, recipe_sha, simnorm_dim, *, bounded_context=True):
    folder = Path(folder)
    receipt = json.loads((folder / "result.json").read_text())
    path = folder / "best.msgpack"
    if (
        receipt["source_policy_sha256"] != policy_sha
        or receipt["source_recipe_sha256"] != recipe_sha
        or receipt["simnorm_dim"] != simnorm_dim
        or receipt.get("bounded_context", True) != bounded_context
        or receipt["history_pairs"] != PAST_PAIRS
        or receipt["checkpoint_sha256"] != sha(path)
    ):
        raise ValueError("Dynamics predictor must come from this Student, recipe and latent space")
    return Predictor(
        ForwardDynamics(tuple(receipt["hidden"])),
        **restored(path),
        simnorm_dim=simnorm_dim,
        bounded_context=bounded_context,
    ), receipt
