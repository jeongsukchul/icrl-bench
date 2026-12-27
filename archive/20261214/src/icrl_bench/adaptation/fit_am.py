"""LASER AM raises fixed-action WORLD-hypothesis cost under conditional FM reference."""

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import from_state_dict, msgpack_restore, to_bytes

from icrl_bench.adaptation.controller import SIGMA0, HypothesisController, load_posterior
from icrl_bench.adaptation.runtime import require_device
from icrl_bench.artifacts import atomic, durable_bytes, log, result, sha
from icrl_bench.flow.adjoint import (
    AdjointConfig,
    lean_adjoint,
    matching_loss,
    sample_training_path,
    terminal_cost_adjoint,
)
from icrl_bench.flow.control import path_control_kl


def fit(store, config, *, cpu=False, resume=None):
    require_device(cpu)
    root = store.root
    model = HypothesisController(store, config["reduction"])
    reference = load_posterior(store)
    params = reference
    cfg = AdjointConfig(steps=config["steps"], sigma0=SIGMA0, inverse_temperature=config["beta"])
    tx = optax.chain(optax.clip_by_global_norm(10), optax.adam(config["lr"]))
    state = tx.init(params)
    with np.load(root / "data/posterior_train.npz") as f:
        history, current = jnp.asarray(f["history"]), jnp.asarray(f["current"])
    with np.load(root / "data/posterior_validation.npz") as f:
        ids = np.random.default_rng(171870).choice(len(f["current"]), 128, replace=False)
        vh, vo = jnp.asarray(f["history"][ids]), jnp.asarray(f["current"][ids])
        identifiers = f["trajectory"][ids]
    _, inverse = np.unique(identifiers, return_inverse=True)
    clusters = int(inverse.max()) + 1
    if clusters < 4:
        raise ValueError("AM validation requires at least four independent trajectories")
    inverse = jnp.asarray(inverse)
    vh, vo = jnp.repeat(vh, 4, 0), jnp.repeat(vo, 4, 0)
    keys = jax.random.split(jax.random.PRNGKey(171871), len(vh))
    folder = store.output(config["name"], cpu=cpu)
    folder.mkdir(parents=True, exist_ok=bool(resume))
    if resume and json.loads((folder / "config.json").read_text()) != config:
        raise ValueError("Resume requires the original AM recipe")
    if not resume:
        atomic(folder / "config.json", config)

    @jax.jit
    def update(p, optimizer, h, o, key):
        condition = model.condition(h, o)

        def base(x, t):
            c = jnp.broadcast_to(condition, x.shape[:-1] + (998,))
            return model.field.apply(reference, c, x, t)

        def policy(c, x, t):
            return model.field.apply(p, c, x, t)

        path = sample_training_path(base, policy, condition, key, cfg)

        def energy(theta):
            value, valid = jax.vmap(model.objective.endpoint)(h, o, theta)
            return value.sum(), (value, valid)

        (_, (values, rows)), grad = jax.value_and_grad(energy, has_aux=True)(
            jax.lax.stop_gradient(path.endpoint)
        )
        terminal = terminal_cost_adjoint(grad, cfg)
        adjoints = lean_adjoint(base, path.states, path.times, terminal, cfg)

        def loss(q):
            return matching_loss(
                base,
                lambda c, x, t: model.field.apply(q, c, x, t),
                condition,
                path.states,
                path.times,
                adjoints,
                cfg,
            )

        objective, derivative = jax.value_and_grad(loss)(p)
        change, optimizer = tx.update(derivative, optimizer, p)
        updated = optax.apply_updates(p, change)
        control = path_control_kl(base, policy, condition, path.states, path.times, cfg).mean()
        valid = (
            rows.all()
            & jnp.isfinite(objective)
            & jnp.stack(
                [jnp.isfinite(a).all() for a in jax.tree_util.tree_leaves((updated, optimizer, grad))]
            ).all()
        )
        return (
            updated,
            optimizer,
            dict(
                loss=objective,
                hypothesis_cost=-values.mean(),
                raw_terminal_gradient_norm=jnp.linalg.norm(grad, axis=-1).mean(),
                path_control_KL=control,
                parameter_update_norm=optax.global_norm(change),
                gradient_norm=optax.global_norm(derivative),
                normalization_floor_fraction=(jnp.linalg.norm(grad, axis=-1) < 1e-6).mean(),
                valid=valid,
            ),
        )

    def plans(p):
        rows = [
            model.plan(p, vh[i : i + 32], vo[i : i + 32], keys[i : i + 32]) for i in range(0, len(vh), 32)
        ]
        return jax.tree_util.tree_map(lambda *a: jnp.concatenate(a), *rows)

    baseline = plans(reference)
    base_cost = baseline["expected_risk"].reshape(128, 4)

    def validate(p):
        out = plans(p)
        delta = (out["expected_risk"].reshape(128, 4) - base_cost).mean(-1)
        gain = delta.mean()
        error = jnp.zeros(clusters).at[inverse].add((delta - gain) / len(delta))
        se = jnp.sqrt(clusters / (clusters - 1) * (error**2).sum())
        return dict(
            cost_gain=gain,
            cluster_SE=se,
            selection_score=gain - 2 * se,
            theta_displacement=jnp.linalg.norm(
                out["theta_proposals"] - baseline["theta_proposals"], axis=-1
            ).mean(),
            clipped_fraction=out["clipped_fraction"].mean(),
            valid=out["valid"].all(),
        )

    best, best_score, best_step, rejected = params, 0.0, 0, 0
    start_step = 0
    signature = dict(
        config=config,
        reference_sha256=sha(root / "runs/posterior_reference/best.msgpack"),
        ensemble_sha256=sha(root / "runs/cost_observed_ensemble8/best.msgpack"),
        data_sha256={
            n: sha(root / "data" / n)
            for n in ["posterior_train.npz", "posterior_validation.npz", "posterior_normalization.npz"]
        },
        implementation_sha256=sha(__file__),
    )
    if resume:
        saved = msgpack_restore(Path(resume).read_bytes())
        if saved["signature"] != json.dumps(signature, sort_keys=True):
            raise RuntimeError("Hypothesis-AM resume inputs changed")
        params = jax.tree_util.tree_map(jnp.asarray, from_state_dict(params, saved["field"]))
        state = jax.tree_util.tree_map(jnp.asarray, from_state_dict(state, saved["optimizer"]))
        best = jax.tree_util.tree_map(jnp.asarray, from_state_dict(best, saved["best"]))
        best_score, best_step = float(saved["best_score"]), int(saved["best_step"])
        rejected, start_step = int(saved["rejected_batches"]), int(saved["step"])
    durable_bytes(folder / "best.msgpack", to_bytes(best))
    started = time.perf_counter()
    for step in range(start_step + 1, config["updates"] + 1):
        for trial in range(3):
            key = jax.random.fold_in(
                jax.random.fold_in(jax.random.PRNGKey(171880 + config["seed"]), step), trial
            )
            ki, kn = jax.random.split(key)
            ids = jax.random.randint(ki, (config["batch"],), 0, len(current))
            proposed, proposed_state, metric = update(params, state, history[ids], current[ids], kn)
            if bool(metric["valid"]):
                params, state = proposed, proposed_state
                break
            rejected += 1
        else:
            raise FloatingPointError("Three invalid hypothesis-AM batches; optimizer unchanged")
        if step == 1 or step % 256 == 0 or step == config["updates"]:
            probe = {k: float(v) for k, v in jax.device_get(validate(params)).items()}
            assert probe.pop("valid")
            train = {k: float(v) for k, v in jax.device_get(metric).items()}
            train.pop("valid")
            eligible = train["path_control_KL"] <= 0.1 and probe["clipped_fraction"] <= 0.02
            if eligible and probe["selection_score"] > best_score:
                best, best_score, best_step = params, probe["selection_score"], step
                durable_bytes(folder / "best.msgpack", to_bytes(best))
            log(
                folder,
                dict(
                    update=step,
                    training=train,
                    validation=probe,
                    eligible=eligible,
                    selected_update=best_step,
                    rejected_batches=rejected,
                    seconds=time.perf_counter() - started,
                ),
            )
            durable_bytes(
                folder / "latest.msgpack",
                to_bytes(
                    dict(
                        field=params,
                        optimizer=state,
                        best=best,
                        best_score=best_score,
                        best_step=best_step,
                        rejected_batches=rejected,
                        step=step,
                        signature=json.dumps(signature, sort_keys=True),
                    )
                ),
            )
            require_device(cpu)
    root = store.root
    result(
        folder,
        config=config,
        checkpoint_sha256=sha(folder / "best.msgpack"),
        selected_update=best_step,
        validation={k: float(v) for k, v in jax.device_get(validate(best)).items()},
        physical_hypothesis_high_cost_tilt=True,
        fixed_reference_action=True,
        critic_heads=8,
        actor_updated=False,
        critic_updated=False,
        ensemble_sha256=sha(root / "runs/cost_observed_ensemble8/best.msgpack"),
        reference_sha256=sha(root / "runs/posterior_reference/best.msgpack"),
        rejected_invalid_batches=rejected,
        discarded_CPU_fixture=cpu,
        seconds=time.perf_counter() - started,
    )
