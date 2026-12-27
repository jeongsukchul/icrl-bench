"""Read scalar logs and task-level evaluations without loading JAX or model weights."""

import csv
import json
import math
from pathlib import Path
from typing import TypedDict

import numpy as np

from icrl_bench.evaluation.episode_metrics import adaptation_curve
from icrl_bench.tasks import XLAND

SPLITS = ("ID", "OOD")
PARAMETERS = """seed eval_seed K H method head_width transformer_width transformer_layers transformer_heads
student_transitions total_transitions teacher_transitions archive_transitions utd worlds
batch microbatch particles hold nfe noise_seed latent_dim chunk epochs envs lr updates steps
posterior ip aggregate sample_cap frozen_estimator history_retained train_steps device
execution pack async_replay fm_refresh no_event_summary effective_microbatch rng_microbatch matmul_precision critic_tokens""".split()


# Extra fields used for matching runs, separate from the original snapshot payload.
# Seed-specific XLand teacher and demonstration hashes are deliberately not part of this key.
COMPARISON_FIELDS = """actor_critic_input_width adapter_presentations attention block dropout env
eval_every eval_worlds initialization replay_trials rollout round_steps selection standardized
train train_hash validation_interval xminigrid archive_sha256 teacher_sha256 adapter_sha256 settings""".split()


def comparison_config(cfg):
    return {k: cfg[k] for k in COMPARISON_FIELDS if k in cfg}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


class RunRecord(TypedDict):
    """Single study, method and seed. Rows use x in the units declared by axes[group]."""

    study: str
    method: str
    seed: str
    source: str
    config: dict
    protocol: dict
    series: dict[str, list[dict[str, int | float]]]
    axes: dict[str, str]


def record(study, method, seed, path, cfg) -> RunRecord:
    meta = {k: cfg[k] for k in PARAMETERS if isinstance(cfg.get(k), (str, int, float, bool))}
    for k in ("estimator", "readout", "explicit", "temperature"):
        if k in cfg.get("treatment", {}):
            meta[k] = cfg["treatment"][k]
    return dict(
        study=study,
        method=method,
        seed=str(seed),
        source=str(path),
        config=meta,
        protocol=comparison_config(cfg),
        series={},
        axes={},
    )


def series(run, group, axis, rows):
    data = [r for r in rows if len(r) > 1]
    if data:
        run["axes"][group] = axis
        run["series"][group] = data


def training(run, path):
    if not path.is_file():
        return
    rows = {}
    axis = None
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            if not line.endswith(b"\n"):
                continue  # A writer may still be appending the final record.
            raise
        if raw.get("stage") not in (None, "training", "fit"):
            continue
        candidates = ("total_interactions", "steps", "update", "updates", "epoch")
        key = next((key for key in candidates if key in raw), None)
        if not key:
            continue
        if axis and axis != key:
            raise ValueError(f"Mixed axes in {path}")
        axis = key
        step = int(raw[key])
        raw.update({"val_" + k: v for k, v in (raw.get("validation") or {}).items()})
        rows[step] = dict(
            x=step,
            **{
                k: v
                for k, v in raw.items()
                if k not in (key, "seed") and type(v) in (int, float) and math.isfinite(v)
            },
        )
    series(run, "train", axis, [rows[x] for x in sorted(rows)])


def episodes(run, group, rewards, costs=None, budgets=None, mse=None):
    values = adaptation_curve(rewards, costs=costs, budgets=budgets)
    names = dict(
        reward_per_episode="return",
        cumulative_return_per_episode="return_sum",
        cost_per_episode="cost",
        cumulative_cost_per_episode="cost_sum",
        mean_cost_through_episode="cost_mean",
        violation_per_episode="violation",
        cumulative_violation_per_episode="violation_prefix",
        cumulative_trial_violation_per_episode="any_violation",
    )
    r = np.asarray(rewards)
    run["config"][group + "_tasks"] = len(r)
    if r.shape[1] != run["config"]["K"]:
        raise ValueError(f"Wrong episode count for {run['source']}")
    rows = []
    for j in range(r.shape[1]):
        row = {names[k]: float(v[j]) for k, v in values.items()}
        row.update(x=j + 1, success=float((r[:, j] > 0).mean()))
        if mse is not None:
            row["latent_mse"] = float(mse[:, j].mean())
        rows.append(row)
    series(run, group, "episode", rows)


def darkpoint(root):
    folders = set(root.glob("*/**/evaluation")) if root.is_dir() else set()
    if (root / "evaluation").is_dir():
        folders.add(root / "evaluation")
    for folder in sorted(folders):
        path = folder.parent
        cfg = read(path / "config.json")
        if cfg.get("task") != "darkpoint" or "seed" not in cfg:
            continue
        arm = cfg.get("latent_input") or path.name
        run = record(root.name, arm, cfg["seed"], path, cfg)
        if not root.name.startswith(("darkpoint", "paired_darkpoint")):
            run["protocol"]["suite"] = "standard"
        training(run, path / "metrics.jsonl")
        latest = {}
        curves = {s: [] for s in SPLITS}
        prep = cfg.get("total_transitions", 0) - cfg.get(
            "student_transitions", cfg.get("total_transitions", 0)
        )
        protocol = None
        for file in sorted(folder.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1):
            if not file.stem.isdigit():
                continue
            ev = read(file)
            signature = tuple(
                ev[k] for k in ("eval_seed", "episodes", "horizon", "history_retained", "worlds_per_cohort")
            )
            if protocol and signature != protocol:
                raise ValueError(f"Changed evaluation protocol at {file}")
            protocol = signature
            run["config"].update(
                eval_seed=signature[0], K=signature[1], H=signature[2], history_retained=signature[3]
            )
            for split in SPLITS:
                block = ev["cohorts"].get(split)
                if not block:
                    continue
                trial = block["by_trial"]
                r, c, b = (np.asarray(trial[k]) for k in ("episode_return", "episode_cost", "initial_budget"))
                if r.shape != (signature[4], signature[1]):
                    raise ValueError(f"Incomplete evaluation at {file}")
                stats = adaptation_curve(r, costs=c, budgets=b)
                point = dict(
                    x=ev["step"] + prep,
                    student_steps=ev["step"],
                    return_sum=stats["cumulative_return_per_episode"][-1],
                    cost=stats["mean_cost_through_episode"][-1],
                    violation=stats["cumulative_violation_per_episode"][-1],
                    success=float((r > 0).mean()),
                )
                curves[split].append(point)
                latest[split] = (r, c, b)
                run["config"][split + "_checkpoint"] = point["x"]
        for split, (r, c, b) in latest.items():
            series(run, "eval_" + split, "total_interactions", curves[split])
            episodes(run, split, r, c, b)
        if run["series"]:
            yield run
    for model in sorted(root.glob("models/*/metrics.jsonl")):
        cfg = read(model.parent / "config.json")
        run = record(root.name + " · fit", model.parent.name, cfg.get("seed", "fixed"), model.parent, cfg)
        if not root.name.startswith(("darkpoint", "paired_darkpoint")):
            run["protocol"]["suite"] = "standard"
        training(run, model)
        if run["series"]:
            yield run


def xland(root):
    ref = read(root / "eval-920/config.json")
    if ref:
        for log in sorted(root.glob("*/*/train.jsonl")):
            folder = log.parent
            arm, seed = folder.parent.name, folder.name
            run = record(root.name, arm, seed, folder, read(folder / "config.json"))
            training(run, log)
            run["config"].update(
                K=ref["K"],
                H=ref["horizon"],
                eval_seed=ref["evaluation_seed"],
                history_retained=ref["history_retained"],
            )
            for split in SPLITS:
                p = root / "eval-920" / f"{split}-{seed}.npz"
                if p.is_file():
                    with np.load(p) as data:
                        episodes(run, split, data[arm + "_return"])
            yield run
        return
    # The joint and posterior evaluators reuse the keys from XLand z64.
    reference = root.parent / "xland_z64" / "eval-920"
    protocol = read(reference / "config.json")
    folders = {p.parent for name in ("metrics.jsonl", "ID.npz", "OOD.npz") for p in root.glob("*/*/" + name)}
    for p in sorted(folders):
        a, b = p.relative_to(root).parts
        method, seed = (b, a) if a.isdigit() else (a, b)
        if not seed.isdigit():
            continue
        cfg = read(p / "config.json")
        run = record(root.name, method, seed, p, {**cfg, **read(p / "evaluation.json")})
        training(run, p / "metrics.jsonl")
        run["config"].update(K=XLAND.episodes, H=XLAND.horizon)
        for split in SPLITS:
            f = p / (split + ".npz")
            if not f.exists():
                continue
            with np.load(f) as data:
                keys_path = reference / f"{split}-{seed}.npz"
                if protocol and keys_path.exists() and "keys" in data:
                    with np.load(keys_path) as ref_data:
                        if not np.array_equal(ref_data["keys"], data["keys"]):
                            raise ValueError(f"Evaluation keys differ in {f}")
                    run["config"]["eval_seed"] = protocol["evaluation_seed"]
                for label in ("history", "reset"):
                    if label + "_return" in data:
                        group = split if label == "history" else split + "_reset"
                        episodes(run, group, data[label + "_return"], mse=data.get(label + "_mse"))
        if run["series"]:
            yield run


def controlled(path, study):
    if not path.exists():
        return
    runs = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if r.get("geometry", "all") != "all" or r.get("estimator_seed") == "mean":
                continue
            if "reward" in r:
                # Experiment C predates the matched run schema. Keep its separate protocol.
                r.update(
                    estimator_seed=r.get("seed", "aggregate"),
                    H=r.get("horizon", r.get("H")),
                    retain_history=r["history_retained"],
                    cumulative_return=r["cumulative_reward"],
                    mean_cost_through_k=r["mean_cost"],
                    violation_through_k=r["episode_violation"],
                    fraction_identified=r.get("resolved", r.get("public_singleton_fraction")),
                )
                r["return"] = r["reward"]
            key = r["method"], r["estimator_seed"], r["modes"]
            if r["retain_history"] not in ("True", "False") or r["split"] not in SPLITS:
                raise ValueError(f"Unknown evaluation split or history flag in {path}")
            cfg = dict(
                K=int(r["K"]),
                H=int(r["H"]),
                eval_seed=int(r["eval_seed"]),
                tasks=int(r["tasks"]),
                history_retained=r["retain_history"] == "True",
            )
            if key not in runs:
                run = record(study + " · M" + key[2], key[0], key[1], path, {})
                run["config"].update(cfg)
                runs[key] = run
            run = runs[key]
            if run["config"] != cfg:
                raise ValueError(f"Changed evaluation protocol for {key} in {path}")
            group = r["split"]
            run["axes"][group] = "episode"
            names = {
                "return": "return",
                "cost": "cost",
                "violation": "violation",
                "cumulative_return": "return_sum",
                "cumulative_cost": "cost_sum",
                "mean_cost_through_k": "cost_mean",
                "violation_through_k": "violation_prefix",
                "fraction_identified": "identified",
                "ambiguous_steps": "ambiguous_steps",
            }
            for extra in ("ambiguous_fraction", "cumulative_ambiguous_steps"):
                if extra in r:
                    names[extra] = extra
            row = {v: float(r[k]) for k, v in names.items() if k in r}
            run["series"].setdefault(group, []).append(dict(x=int(r["k"]), **row))
    for run in runs.values():
        for split, rows in run["series"].items():
            rows.sort(key=lambda row: row["x"])
            if [row["x"] for row in rows] != list(range(1, run["config"]["K"] + 1)):
                raise ValueError(f"Incomplete {split} curve for {run['method']} in {path}")
        yield run


def fit_losses(root):
    for file in sorted(root.glob("*/loss.csv")):
        fit = read(file.parent / "fit.json")
        if "updates" not in fit:
            continue
        with file.open() as stream:
            names = next(stream).lstrip("# ").strip().split(",")
            rows = [
                dict(x=i, **{k + "_loss": float(v) for k, v in zip(names, values, strict=True)})
                for i, values in enumerate(csv.reader(stream), 1)
            ]
        if len(rows) != fit["updates"]:
            raise ValueError(f"Wrong update count in {file}")
        run = record(root.name + " · fit", "posterior", file.parent.name, file, fit)
        series(run, "train", "update", rows)
        yield run


def _has_controlled_layout(study):
    cfg = study.get("cfg")
    return isinstance(cfg, dict) and {"train_range", "ood_range", "hazards"}.issubset(cfg)


def darkpoint_study(root):
    """Identify the controlled task by its public candidate protocol, never by the estimator."""
    study = read(root / "config.json")
    controlled_task = root.name.startswith(("darkpoint_decision", "experiment_c", "darkpoint_multimodal"))
    if controlled_task or _has_controlled_layout(study):
        # The original decision rollouts failed the pairing audit. Never fall back to them.
        matched = root.name.startswith("darkpoint_decision") or (root / "matched/curves.csv").exists()
        source = root / "matched" if matched else root
        protocol = read(source / "config.json") or study
        curves = controlled(source / "curves.csv", root.name)
        controls = () if matched else controlled(root / "controls/curves.csv", root.name + " controls")
        for records, recipe in ((curves, protocol), (controls, protocol), (fit_losses(root), study)):
            for run in records:
                run["protocol"] = {
                    "suite": "multimodal",
                    "teacher_sha256": recipe.get("teacher_sha256"),
                    "controlled": {k: v for k, v in recipe.get("cfg", {}).items() if k != "seeds"},
                }
                yield run
    else:
        yield from darkpoint(root)


def collect(base):
    for root in sorted(Path(base).iterdir()):
        if not root.is_dir():
            continue
        if root.name.startswith(("darkpoint_", "paired_darkpoint", "experiment_c")):
            yield from darkpoint_study(root)
        elif root.name.startswith("xland_") and root.name != "xland_audit":
            yield from xland(root)
        elif (root / "config.json").is_file():
            cfg = read(root / "config.json")
            spec = cfg.get("study")
            if (isinstance(spec, dict) and "arms" in spec) or _has_controlled_layout(cfg):
                yield from darkpoint_study(root)
