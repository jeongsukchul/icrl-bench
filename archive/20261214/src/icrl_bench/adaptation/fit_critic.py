"""Fit eight existing Q heads to actual observed collision windows only."""

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import to_bytes

from icrl_bench.adaptation.critic import predictions
from icrl_bench.adaptation.functional import cost_q
from icrl_bench.adaptation.metrics import summarize
from icrl_bench.adaptation.runtime import require_device
from icrl_bench.artifacts import atomic, durable_bytes, log, result, sha


def bootstrap(trajectory, target):
    unique, inv = np.unique(trajectory, return_inverse=True)
    pos = np.zeros(len(unique), bool)
    np.logical_or.at(pos, inv, target > 0)
    order = np.argsort(inv, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    pools_pos, pools_neg, prevalence = [], [], []
    for head in range(8):
        rng = np.random.default_rng(171820 + head)
        drawn = np.r_[
            rng.choice(np.flatnonzero(pos), pos.sum(), replace=True),
            rng.choice(np.flatnonzero(~pos), (~pos).sum(), replace=True),
        ]
        ids = np.concatenate([groups[i] for i in drawn])
        p, n = ids[target[ids] > 0], ids[target[ids] == 0]
        prevalence.append(len(p) / len(ids))
        pools_pos.append(rng.choice(p, 65536, replace=True))
        pools_neg.append(rng.choice(n, 262144, replace=True))
    return np.stack(pools_pos), np.stack(pools_neg), np.asarray(prevalence, np.float32)


def fit(store, updates=16384, *, cpu=False):
    require_device(cpu)
    root = store.root
    store.dataset()
    with np.load(root / "data/critic_train.npz") as f:
        train = {k: f[k] for k in f.files}
    with np.load(root / "data/critic_validation.npz") as f:
        val = {k: f[k] for k in f.files}
    assert len(np.unique(val["trajectory"][val["target"] > 0])) >= 4
    assert not set(train["trajectory"]) & set(val["trajectory"])
    pp, pn, prior = bootstrap(train["trajectory"], train["target"])
    x, y = jnp.asarray(train["features"]), jnp.asarray(train["target"])
    pp, pn, prior = jnp.asarray(pp), jnp.asarray(pn), jnp.asarray(prior)
    original = store.frozen()["cost_value"]
    params = jax.tree_util.tree_map(lambda a: jnp.stack([a] * 8), original)
    rate = float((train["target"] > 0).mean())
    params["params"]["Dense_3"]["bias"] += np.log(rate / (1 - rate))
    tx = optax.chain(optax.clip_by_global_norm(10), optax.adam(3e-5))
    optimizer = jax.vmap(tx.init)(params)
    folder = store.output("cost_observed_ensemble8", cpu=cpu)
    folder.mkdir(parents=True, exist_ok=False)

    def head_step(p, state, ids, weight):
        def objective(q):
            raw = cost_q(q, x[ids])
            return jnp.mean(optax.sigmoid_binary_cross_entropy(raw, y[ids]) * weight) / max(rate, 1e-4)

        loss, grad = jax.value_and_grad(objective)(p)
        update, state = tx.update(grad, state, p)
        return optax.apply_updates(p, update), state, loss

    @jax.jit
    def chunk(p, state, start):
        def one(carry, step):
            kp, kn = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(171830), step))
            ip = jax.random.randint(kp, (8, 128), 0, pp.shape[1])
            inn = jax.random.randint(kn, (8, 128), 0, pn.shape[1])
            ids = jnp.concatenate([jnp.take_along_axis(pp, ip, -1), jnp.take_along_axis(pn, inn, -1)], -1)
            # Balanced proposal with importance weights preserves the bootstrapped
            # population objective; positive examples are present in every batch.
            weights = jnp.concatenate(
                [
                    jnp.broadcast_to(2 * prior[:, None], (8, 128)),
                    jnp.broadcast_to(2 * (1 - prior[:, None]), (8, 128)),
                ],
                -1,
            )
            p, state, loss = jax.vmap(head_step)(*carry, ids, weights)
            return (p, state), loss.mean()

        return jax.lax.scan(one, (p, state), start + jnp.arange(256))

    infer = jax.jit(predictions)

    def validate(p):
        preds = np.concatenate(
            [
                np.asarray(infer(p, jnp.asarray(val["features"][i : i + 1024])))
                for i in range(0, len(val["target"]), 1024)
            ],
            -1,
        )
        return {
            label: summarize(val["target"], fn(preds, axis=0), val["trajectory"])
            for label, fn in [("mean", np.mean), ("min", np.min)]
        }

    before = validate(params)
    best, score, best_step = params, float("inf"), 0
    started = time.perf_counter()
    if updates < 1 or updates % 256:
        raise ValueError("Critic updates must be a positive multiple of 256")
    for start in range(0, updates, 256):
        (params, optimizer), losses = chunk(params, optimizer, start)
        assert np.isfinite(np.asarray(losses)).all()
        metrics = validate(params)
        # Equal positive/negative validation error prevents a near-zero model
        # winning on negative-only aggregate MSE. Unweighted metrics remain logged.
        new_score = (metrics["mean"]["balanced_MSE"] + metrics["min"]["balanced_MSE"]) * 0.5
        if new_score < score:
            best, score, best_step = params, new_score, start + 256
            durable_bytes(folder / "best.msgpack", to_bytes(best))
        log(
            folder,
            dict(
                update=start + 256,
                training=dict(loss=float(np.asarray(losses).mean())),
                validation=metrics,
                selected_update=best_step,
                seconds=time.perf_counter() - started,
            ),
        )
        require_device(cpu)
    root = store.root
    final = validate(best)
    atomic(
        folder / "config.json",
        dict(
            updates=updates,
            heads=8,
            lr=3e-5,
            batch_per_head=256,
            importance_weighted_balanced_sampling=True,
            output_activation="sigmoid",
            targets="observed discounted collision cost",
        ),
    )
    result(
        folder,
        selected_update=best_step,
        checkpoint_sha256=sha(folder / "best.msgpack"),
        heads=8,
        initial_validation=before,
        validation=final,
        observed_collision_validation=True,
        bootstrapped_targets_used=False,
        actor_updated=False,
        output_activation="sigmoid",
        target_horizon=1024,
        target_gamma=0.9999,
        dataset_sha256={n: sha(root / "data" / n) for n in ["critic_train.npz", "critic_validation.npz"]},
        discarded_CPU_fixture=cpu,
        seconds=time.perf_counter() - started,
        interpretation="Discounted collision prediction; the ensemble is not assumed epistemically calibrated",
    )
