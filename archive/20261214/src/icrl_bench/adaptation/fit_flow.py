"""Supervised conditional FM: history/current plus Gaussian noise -> true ID theta."""

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import to_bytes

from icrl_bench.adaptation.controller import SIGMA0
from icrl_bench.adaptation.runtime import require_device
from icrl_bench.artifacts import durable_bytes, log, result, sha
from icrl_bench.flow.adjoint import VectorField, condition_from_reference


def dataset(store, role):
    root = store.root
    with np.load(root / "data" / f"posterior_{role}.npz") as f:
        condition = np.concatenate([f["history"].reshape(-1, 900), f["current"]], -1)
        theta = f["theta"]
    with np.load(root / "data/posterior_normalization.npz") as f:
        condition = (condition - f["mean"]) / f["scale"]
    return jnp.asarray(condition), jnp.asarray(theta)


def fit(store, updates=32768, *, cpu=False, initialize=None):
    require_device(cpu)
    root = store.root
    store.dataset()
    x, theta = dataset(store, "train")
    xv, tv = dataset(store, "validation")
    field = VectorField(hidden=tuple(store.recipe().get("flow", {}).get("hidden", [512] * 4)))
    from icrl_bench.artifacts import restored

    params = (
        restored(initialize)
        if initialize
        else field.init(jax.random.PRNGKey(171849), x[:1], jnp.zeros((1, 8)), jnp.zeros((1, 1)))
    )
    if initialize and params["params"]["MLP_0"]["Dense_0"]["kernel"].shape[0] == 9:
        params = condition_from_reference(params, 998)
    tx = optax.chain(optax.clip_by_global_norm(10), optax.adam(1e-4))
    optimizer = tx.init(params)
    folder = store.output("posterior_reference", cpu=cpu)
    folder.mkdir(parents=True, exist_ok=False)

    def objective(p, c, target, key):
        kx, kt = jax.random.split(key)
        source = SIGMA0 * jax.random.normal(kx, target.shape)
        t = jax.random.uniform(kt, (len(target), 1))
        mixed = (1 - t) * source + t * target
        return jnp.square(field.apply(p, c, mixed, t) - (target - source)).mean()

    @jax.jit
    def chunk(p, state, start):
        def step(carry, i):
            p, state = carry
            ki, kn = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(171850), i))
            ids = jax.random.randint(ki, (256,), 0, len(x))
            loss, grad = jax.value_and_grad(objective)(p, x[ids], theta[ids], kn)
            change, state = tx.update(grad, state, p)
            return (optax.apply_updates(p, change), state), loss

        return jax.lax.scan(step, (p, state), start + jnp.arange(512))

    ids = np.random.default_rng(171851).choice(len(xv), min(4096, len(xv)), replace=False)
    evaluate = jax.jit(lambda p: objective(p, xv[ids], tv[ids], jax.random.PRNGKey(171852)))
    initial = float(evaluate(params))
    best, best_score, best_step = params, initial, 0
    durable_bytes(folder / "best.msgpack", to_bytes(best))
    started = time.perf_counter()
    if updates < 1 or updates % 512:
        raise ValueError("Flow updates must be a positive multiple of 512")
    for start in range(0, updates, 512):
        (params, optimizer), losses = chunk(params, optimizer, start)
        assert np.isfinite(np.asarray(losses)).all()
        score = float(evaluate(params))
        if score < best_score:
            best, best_score, best_step = params, score, start + 512
            durable_bytes(folder / "best.msgpack", to_bytes(best))
        log(
            folder,
            dict(
                update=start + 512,
                training=dict(FM_MSE=float(np.asarray(losses).mean())),
                validation=dict(FM_MSE=score, initial_MSE=initial),
                selected_update=best_step,
                seconds=time.perf_counter() - started,
            ),
        )
        require_device(cpu)
    root = store.root
    result(
        folder,
        selected_update=best_step,
        validation_FM_MSE=best_score,
        initial_FM_MSE=initial,
        checkpoint_sha256=sha(folder / "best.msgpack"),
        updates=updates,
        batch=256,
        source="Gaussian sigma0=.2606882589",
        target="Actual ID theta with history/current condition",
        inverse_encoder_used=False,
        privileged_theta_at_deployment=False,
        condition_dimension=998,
        theta_dimension=8,
        actor_updated=False,
        initialization="expanded unconditional reference" if initialize else "random conditional field",
        initialization_sha256=sha(initialize) if initialize else None,
        dataset_sha256={
            n: sha(root / "data" / n)
            for n in ["posterior_train.npz", "posterior_validation.npz", "posterior_normalization.npz"]
        },
        discarded_CPU_fixture=cpu,
        seconds=time.perf_counter() - started,
    )
