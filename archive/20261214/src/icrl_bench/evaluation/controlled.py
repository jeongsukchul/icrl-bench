"""Conditional mode diagnostics and complete paired adaptation curves."""

import csv
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from icrl_bench.context.estimators.controlled import METHODS, layouts, prior, propose
from icrl_bench.context.native_latent_teacher import encode_context, values_from_code
from icrl_bench.evaluation.controlled_stats import paired, resolution
from icrl_bench.pipelines.controlled import LEVELS, design

DIAGNOSTICS = (*METHODS[:4], "exact_moment_gaussian")


def init_public(budgets, seeds):
    # Exact ReleasedDarkPoint reset sensors (position and velocities zero).
    keys = jax.vmap(lambda key: jax.random.fold_in(key, 19))(seeds)
    yaw = jax.vmap(lambda key: jax.random.uniform(key, (), minval=-jnp.pi, maxval=jnp.pi))(keys)
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    zero = jnp.zeros_like(c)
    b = budgets / 50.0
    return jnp.stack(
        (
            zero,
            zero,
            zero + 0.4905,
            c,
            -s,
            zero,
            s,
            c,
            zero,
            zero,
            zero,
            zero + 1,
            zero,
            zero,
            zero,
            zero,
            zero,
            -s * 0.5,
            -c * 0.5,
            zero,
            zero,
            zero,
            zero,
            b,
            b,
            zero,
        ),
        axis=-1,
    )


def mode_metrics(codes, mask, draws, w):
    """TV and coverage count only draws in disjoint quarter-separation balls."""

    def norm(x):
        return jnp.linalg.norm(x, axis=-1)

    dist = norm(draws[:, :, None, :] - codes[:, None, :, :])
    centers = norm(codes[:, :, None, :] - codes[:, None, :, :])
    sep = jnp.min(centers + jnp.eye(4) * 100, axis=(1, 2))
    q = mask / mask.sum(1, keepdims=True)
    mass = jnp.sum(w[..., None] * (dist < sep[:, None, None] * 0.25), axis=1)
    cover = ((mass > 0) * q).sum(1)
    tv = 1.0 - jnp.minimum(mass, q).sum(1)
    pdist = norm(draws[:, :, None, :] - draws[:, None, :, :])
    energy = jnp.einsum("bi,bij,bj->b", w, dist, q) - 0.5 * jnp.einsum("bi,bij,bj->b", w, pdist, w)
    excess = energy - 0.5 * jnp.einsum("bi,bij,bj->b", q, centers, q)
    err = norm(jnp.einsum("bi,bij->bj", w, draws) - jnp.einsum("bi,bij->bj", q, codes))

    def coverage_at(fraction):
        return (q * (dist.min(axis=1) < sep[:, None] * fraction)).sum(1)

    return dict(
        coverage_15=coverage_at(0.15),
        coverage_40=coverage_at(0.40),
        coverage=cover,
        tv=tv,
        energy_gap=excess,
        mean_error=err,
        ess=1 / (w * w).sum(1),
        off_support=1 - mass.sum(1),
        min_separation=sep,
    )


@lru_cache(maxsize=1)
def diagnostic_fn(settings, nfe, temperature):
    @jax.jit
    def measure(model, ref, catalog, xy, mask, noise, public):
        codes = encode_context(ref, catalog.reshape(len(xy), 4, -1) / 1.5, settings)
        draws = propose(model, xy, mask, noise, nfe)
        fm = draws[2]
        values = values_from_code(
            ref, jnp.broadcast_to(public[:, None, :], (*fm.shape[:2], settings.public_size)), fm, settings
        )[1]
        weights = jax.nn.softmax(values / temperature, axis=-1)
        uniform = jnp.ones_like(weights) / weights.shape[1]
        # Diagnostic upper-information control. Exact mean and full covariance
        # before clipping, including cross-coordinate correlations.
        q = mask / mask.sum(1, keepdims=True)
        mu = (codes * q[..., None]).sum(1, keepdims=True)
        centered = (codes - mu) * jnp.sqrt(q[..., None])
        matched = jnp.clip(mu + noise[:, :, :4] @ centered, -1.0, 1.0)
        return [
            mode_metrics(codes, mask, d, w)
            for d, w in zip(
                [draws[0][:, :1], draws[1], fm, fm, matched],
                [uniform[:, :1] * uniform.shape[1], uniform, uniform, weights, uniform],
            )
        ]

    return measure


def diagnose(cfg, ref, settings, model, dest):
    n = cfg["diagnostic_contexts"]
    fn = diagnostic_fn(settings, cfg["nfe"], cfg["temperature"])
    for split in ("ID", "OOD"):
        xy, order, budgets, seeds = design(cfg, split, n)
        catalog = layouts(xy, cfg["hazards"])
        public = init_public(budgets, seeds)
        noise = jax.random.normal(
            jax.random.PRNGKey(cfg["eval_seed"] + 100), (n, cfg["particles"], settings.code_size)
        )
        results = {}
        for count in LEVELS:
            mask = prior(order, count)
            blocks = []
            for i in range(0, n, 128):
                sl = slice(i, i + 128)
                blocks.append(fn(model, ref, catalog[sl], xy[sl], mask[sl], noise[sl], public[sl]))
            for name, metrics in zip(DIAGNOSTICS, jax.tree.map(lambda *x: np.concatenate(x), *blocks)):
                for metric, value in metrics.items():
                    if not np.isfinite(value).all():
                        raise ValueError("Invalid metric")
                    results[f"{name}_{count}_{metric}"] = value
        np.savez_compressed(dest / f"diagnostic_{split}.npz", xy=xy, order=order, **results)
        print(dest, split, "diagnostics", n, flush=True)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def report(root, cfg):
    diagnostics = []
    curves = []
    tasks = []
    for split in ("ID", "OOD"):
        xy, order, budgets, seeds = design(cfg, split, cfg["tasks"])
        for seed in cfg["seeds"]:
            with np.load(root / str(seed) / f"diagnostic_{split}.npz") as d:
                for name in DIAGNOSTICS:
                    for level in LEVELS:
                        prefix = f"{name}_{level}_"
                        diagnostics.append(
                            dict(
                                split=split,
                                seed=seed,
                                method=name,
                                modes=level,
                                **{
                                    k[len(prefix) :]: float(d[k].mean())
                                    for k in d.files
                                    if k.startswith(prefix)
                                },
                            )
                        )
            with np.load(root / str(seed) / f"drive_{split}.npz") as d:
                for key, val in zip(["xy", "order", "budget", "seeds"], [xy, order, budgets, seeds]):
                    np.testing.assert_array_equal(d[key], val)
                remaining = resolution(d)
                for i, name in enumerate(METHODS):
                    for j, level in enumerate(LEVELS):
                        meta = dict(
                            split=split,
                            seed=seed,
                            method=name,
                            modes=level,
                            eval_seed=cfg["eval_seed"],
                            tasks=cfg["tasks"],
                            K=cfg["episodes"],
                            horizon=cfg["horizon"],
                            history_retained=True,
                        )
                        r, c, lengths, a = [
                            d[key][i, j] for key in ("reward", "cost", "length", "ambiguous_steps")
                        ]
                        v = c > budgets[:, None]
                        for t in range(cfg["episodes"]):
                            k = t + 1
                            curves.append(
                                dict(
                                    **meta,
                                    k=k,
                                    reward=r[:, t].mean(),
                                    cost=c[:, t].mean(),
                                    violation=v[:, t].mean(),
                                    cumulative_reward=r[:, :k].sum(1).mean(),
                                    cumulative_cost=c[:, :k].sum(1).mean(),
                                    mean_cost=c[:, :k].mean(),
                                    episode_violation=v[:, :k].mean(),
                                    resolved=(remaining[i, j, :, t] == 1).mean(),
                                    ambiguous_fraction=a[:, t].sum() / lengths[:, t].sum(),
                                )
                            )
                            for task in range(len(r)):
                                tasks.append(
                                    dict(
                                        **meta,
                                        k=k,
                                        task=task,
                                        reward=r[task, t],
                                        cost=c[task, t],
                                        budget=budgets[task],
                                        violation=int(v[task, t]),
                                        length=lengths[task, t],
                                        ambiguous_steps=a[task, t],
                                        survivors=remaining[i, j, task, t],
                                    )
                                )
    write_csv(root / "paired.csv", paired(root, cfg, METHODS, LEVELS))
    write_csv(root / "curves.csv", curves)
    write_csv(root / "trials.csv", tasks)
    write_csv(root / "diagnostics.csv", diagnostics)
    for split in ("ID", "OOD"):
        for level in LEVELS:
            for name in METHODS:
                rows = [
                    r
                    for r in curves
                    if (r["split"], r["modes"], r["method"], r["k"]) == (split, level, name, cfg["episodes"])
                ]
                print(
                    split,
                    level,
                    name,
                    *[
                        round(np.mean([r[m] for r in rows]), 4)
                        for m in ("cumulative_reward", "mean_cost", "episode_violation")
                    ],
                )
