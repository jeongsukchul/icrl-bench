"""Lean-adjoint tilting of the latent FM world prior under a fixed action."""

import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import to_bytes

from icrl_bench.adaptation.functional import cost_q, features, motor
from icrl_bench.adaptation.latent_flow import _flow_output_transform, load_student
from icrl_bench.artifacts import durable_bytes, log, restored, result, sha
from icrl_bench.flow.adjoint import (
    AdjointConfig,
    VectorField,
    lean_adjoint,
    matching_loss,
    sample_training_path,
    terminal_cost_adjoint,
)
from icrl_bench.flow.control import path_control_kl
from icrl_bench.flow.integrators import sample_heun_ode
from icrl_bench.rma.models import CURRENT, HISTORY, LATENT, PAIR


def fit(
    student,
    teacher,
    data,
    reference_data,
    reference_flow,
    output,
    seed,
    *,
    updates=8192,
    training_steps=64,
    eval_steps=16,
    batch=32,
    beta=1.0,
    learning_rate=1e-5,
):
    """Fit a world flow from ID histories while preserving the FM action sampler."""
    student, teacher, data = Path(student), Path(teacher), Path(data)
    reference_data, reference_flow, output = Path(reference_data), Path(reference_flow), Path(output)
    if updates < 1 or batch < 1:
        raise ValueError("AM updates and batch size must be positive")
    policy_sha = sha(student / "policy.msgpack")
    reference_sha = sha(reference_flow / "best.msgpack")
    reference_receipt = json.loads((reference_flow / "result.json").read_text())
    data_receipt = json.loads((data / "result.json").read_text())
    normal_path = reference_data / "normalization.npz"
    assert reference_receipt["source_policy_sha256"] == data_receipt["source_policy_sha256"] == policy_sha
    assert reference_receipt["checkpoint_sha256"] == reference_sha
    assert reference_receipt["normalization_sha256"] == sha(normal_path)
    assert data_receipt["data_sha256"] == sha(data / "pairs.npz")
    assert not data_receipt["OOD_used_for_training"] and data_receipt["critic_history_length"] == HISTORY

    params, recipe = load_student(student)
    teacher_params = restored(teacher / "policy.msgpack")["params"]
    q = params["cost_value"]
    assert to_bytes(q) == to_bytes(teacher_params["cost_value"])
    assert to_bytes(params["policy"]["teacher"]) == to_bytes(teacher_params["policy"])
    q_sha = hashlib.sha256(to_bytes(q)).hexdigest()
    simnorm_dim = recipe["teacher"].get("simnorm_dim")
    transform_name, project = _flow_output_transform(
        reference_receipt.get("target_space", "latent"), simnorm_dim
    )
    field = VectorField(hidden=tuple(reference_receipt["hidden"]), dimension=LATENT)
    reference = restored(reference_flow / "best.msgpack")
    source_scale = reference_receipt["source_scale"]
    cfg = AdjointConfig(
        steps=training_steps,
        sigma0=source_scale,
        inverse_temperature=beta,
        clip_terminal_gradient=False,
        normalize_terminal_gradient=False,
    )
    ode = AdjointConfig(steps=eval_steps, sigma0=source_scale)

    history_length = reference_receipt["history_length"]
    dimension = history_length * PAIR + CURRENT + LATENT
    assert data_receipt["history_length"] == history_length
    with np.load(data / "pairs.npz", allow_pickle=False) as pairs:
        condition = pairs["condition"]
        history = pairs["critic_history"]
        held, worlds = pairs["validation"], pairs["world"]
    assert history.shape == (len(condition), HISTORY, PAIR) and condition.shape[1] == dimension
    assert not np.intersect1d(worlds[~held], worlds[held]).size
    np.testing.assert_array_equal(
        history[:, -history_length:].reshape(len(history), -1), condition[:, : history_length * PAIR]
    )
    with np.load(normal_path, allow_pickle=False) as normal:
        mean, scale = normal["mean"], normal["scale"]
    assert mean.shape == scale.shape == (dimension,) and np.min(scale) > 0
    current = jnp.asarray(condition[:, -CURRENT - LATENT : -LATENT])
    nominal_context = jnp.asarray(condition[:, -LATENT:])
    nominal_action = jnp.tanh(motor(params, current, nominal_context)[0])
    rows = (jnp.asarray((condition - mean) / scale), jnp.asarray(history), current, nominal_action)

    rng = np.random.default_rng(seed)
    train = np.flatnonzero(~held)
    validation = np.asarray(
        [rng.choice(np.flatnonzero(held & (worlds == world))) for world in np.unique(worlds[held])]
    )
    if len(train) < batch or len(validation) < 4:
        raise ValueError("AM requires a full batch and at least four held-out worlds")
    draws = 8
    held_rows = tuple(jnp.repeat(a[validation], draws, axis=0) for a in rows)
    train_rows = tuple(a[train] for a in rows)

    def cost(z, h, o, a):
        return cost_q(q, features(o, z, a, h))

    def ode_draw(weights, condition, key):
        return sample_heun_ode(lambda c, x, t: field.apply(weights, c, x, t), condition, key, ode, project)

    def reference_on(condition):
        def base(x, t):
            return field.apply(reference, jnp.broadcast_to(condition, x.shape[:-1] + (dimension,)), x, t)

        return base

    @jax.jit
    def cost_scale(batch_rows):
        c, h, o, a = batch_rows
        _, raw = ode_draw(reference, c, jax.random.PRNGKey(seed + 1))
        grad = jax.grad(lambda x: cost(project(x), h, o, a).sum())(raw)
        return jnp.linalg.norm(grad, axis=-1).mean()

    calibration = rng.choice(train, size=min(512, len(train)), replace=False)
    gradient_scale = float(cost_scale(tuple(a[calibration] for a in rows)))
    if not np.isfinite(gradient_scale) or gradient_scale <= 0:
        raise ValueError("The frozen Teacher cost has no finite context gradient")
    gradient_scale = max(gradient_scale, 1e-6)
    tx = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(learning_rate))
    block_size = min(updates, 256)
    if updates % block_size:
        raise ValueError("AM updates must be divisible by the training block size")

    @jax.jit
    def update_block(weights, optimizer, start):
        def one(carry, step):
            weights, optimizer = carry
            ki, kn = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), step))
            ids = jax.random.randint(ki, (batch,), 0, len(train))
            c, h, o, a = (array[ids] for array in train_rows)
            base = reference_on(c)

            def policy(c, x, t):
                return field.apply(weights, c, x, t)

            path = sample_training_path(base, policy, c, kn, cfg, project)
            # The nominal action is fixed. Minimizing negative Q tilts world hypotheses toward larger cost.
            grad = jax.grad(lambda x: -cost(project(x), h, o, a).sum() / gradient_scale)(
                path.unprojected_endpoint
            )
            adjoints = lean_adjoint(base, path.states, path.times, terminal_cost_adjoint(grad, cfg), cfg)

            def loss(model):
                return matching_loss(
                    base,
                    lambda c, x, t: field.apply(model, c, x, t),
                    c,
                    path.states,
                    path.times,
                    adjoints,
                    cfg,
                )

            value, gradient = jax.value_and_grad(loss)(weights)
            change, optimizer = tx.update(gradient, optimizer, weights)
            return (optax.apply_updates(weights, change), optimizer), value

        (weights, optimizer), losses = jax.lax.scan(one, (weights, optimizer), start + jnp.arange(block_size))
        return weights, optimizer, losses.mean()

    @jax.jit
    def probe(weights):
        c, h, o, a = held_rows
        z, _ = ode_draw(weights, c, jax.random.PRNGKey(seed + 2))
        base = reference_on(c)

        def policy(c, x, t):
            return field.apply(weights, c, x, t)

        path = sample_training_path(base, policy, c, jax.random.PRNGKey(seed + 3), cfg, project)
        kl = path_control_kl(base, policy, c, path.states, path.times, cfg).mean()
        return z, cost(z, h, o, a), cost(path.endpoint, h, o, a).mean(), kl

    base_z, base_cost, base_sde_cost, _ = jax.device_get(probe(reference))
    best_score, best_step = -np.inf, 0
    weights, optimizer = reference, tx.init(reference)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    for start in range(0, updates, block_size):
        weights, optimizer, loss = update_block(weights, optimizer, start)
        z, predicted_cost, sde_cost, kl = jax.device_get(probe(weights))
        delta = (predicted_cost - base_cost).reshape(len(validation), draws).mean(-1)
        z_by_history = z.reshape(len(validation), draws, LATENT)
        metrics = dict(
            loss=float(loss),
            ode_mean_cost=float(predicted_cost.mean()),
            ode_paired_gain=float(delta.mean()),
            ode_paired_gain_se=float(delta.std(ddof=1) / np.sqrt(len(delta))),
            ode_mean_latent_displacement=float(np.linalg.norm(z - base_z, axis=-1).mean()),
            ode_within_history_latent_rms=float(
                np.sqrt(np.square(z_by_history - z_by_history.mean(1, keepdims=True)).sum(-1).mean())
            ),
            sde_cost_gain=float(sde_cost - base_sde_cost),
            sde_path_control_kl=float(kl),
            sde_objective_gain=float(beta * (sde_cost - base_sde_cost) / gradient_scale - kl),
        )
        metrics["validation_score"] = beta * (
            metrics["ode_paired_gain"] - 2 * metrics["ode_paired_gain_se"]
        ) / gradient_scale - float(kl)
        if not all(np.isfinite(list(metrics.values()))):
            raise FloatingPointError("Non-finite Direct-z AM fit")
        step = start + block_size
        if metrics["validation_score"] > best_score:
            best_score, best_step, best_metrics = metrics["validation_score"], step, metrics
            durable_bytes(output / "best.msgpack", to_bytes(weights))
        log(
            output,
            dict(
                update=step,
                selected_update=best_step,
                validation=metrics,
                seconds=time.perf_counter() - started,
            ),
        )

    base_z = base_z.reshape(len(validation), draws, LATENT)
    base_spread = np.sqrt(np.square(base_z - base_z.mean(1, keepdims=True)).sum(-1).mean())
    result(
        output,
        seed=seed,
        updates=updates,
        training_steps=training_steps,
        eval_steps=eval_steps,
        batch=batch,
        beta=beta,
        learning_rate=learning_rate,
        terminal_gradient_scale=gradient_scale,
        train_rows=len(train),
        held_out_worlds=len(validation),
        repeated_draws=draws,
        endpoint_energy="negative frozen Teacher Q at the fixed Nominal action and projected z",
        reference_ode_cost=float(base_cost.mean()),
        reference_ode_within_history_latent_rms=float(base_spread),
        selected_update=best_step,
        validation=best_metrics,
        sample_output_transform=transform_name,
        flow_history_length=history_length,
        critic_history_length=HISTORY,
        source_policy_sha256=policy_sha,
        reference_sha256=reference_sha,
        cost_critic_source="teacher",
        cost_critic_sha256=q_sha,
        training_data_sha256=data_receipt["data_sha256"],
        checkpoint_sha256=sha(output / "best.msgpack"),
        seconds=time.perf_counter() - started,
    )
