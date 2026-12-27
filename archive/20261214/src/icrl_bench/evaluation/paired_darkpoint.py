"""Reconstruct per-seed adaptation curves only after matching evaluation worlds."""

import csv
import json
from pathlib import Path

import numpy as np

from icrl_bench.evaluation.episode_metrics import adaptation_curve
from icrl_bench.pipelines.darkpoint_study import FIELDS, validate
from icrl_bench.tasks import DARKPOINT


def curve(row, worlds, episodes):
    trial = row["by_trial"]
    reward = np.array(trial["episode_return"])
    if reward.shape != (worlds, episodes):
        raise ValueError("Incomplete task-level arrays")
    values = adaptation_curve(reward, costs=trial["episode_cost"], budgets=trial["initial_budget"])
    for name, value in values.items():
        np.testing.assert_allclose(value, row[name], atol=1e-6, err_msg=name)
    return values


def matched_signature(manifest, record, arm, seed, adapters):
    """Reject mixed policy runs or differing checkpoints for one posterior."""
    cfg = manifest["study"]
    treatment = cfg["arms"][arm]
    expected = dict(
        task=DARKPOINT.name,
        seed=seed,
        latent_input=arm,
        treatment=treatment,
        teacher_sha256=manifest["teacher"],
        archive_sha256=manifest["archive"],
        batch=cfg["batch_size"],
        total_transitions=cfg["total_steps"],
        frozen_estimator=True,
        history_retained=True,
        standardized=True,
    )
    for k in FIELDS - {"batch_size", "total_steps"}:
        expected[k] = cfg[k]
    for k, value in expected.items():
        if record.get(k) != value:
            raise ValueError(f"Mismatch in {k} for {arm}, seed {seed}")
    method = treatment["estimator"]
    digest = record["adapter_sha256"]
    if not digest or adapters.setdefault(method, digest) != digest:
        raise ValueError(f"Changed frozen posterior for {method}")
    variable = {"seed", "latent_input", "device", "adapter_sha256", "treatment"}
    return {k: v for k, v in record.items() if k not in variable}


def report(root):
    root = Path(root)
    manifest = json.loads((root / "config.json").read_text())
    cfg = manifest["study"]
    matched = cfg.get("matched", False)
    if matched:
        validate(cfg)
    adapters = {"fm": manifest.get("fm")}
    common = None
    rows = []
    fingerprints = {}
    for seed in cfg["seeds"]:
        for arm in cfg["arms"]:
            folder = root / f"seed_{seed}" / arm
            record = json.loads((folder / "config.json").read_text())
            if matched:
                signature = matched_signature(manifest, record, arm, seed, adapters)
                if common is not None and common != signature:
                    raise ValueError(f"Training conditions differ at {folder}")
                common = signature
            step = record["student_transitions"]
            done = json.loads((folder / "complete.json").read_text())
            if (
                not done["completed"]
                or done["steps"] != step
                or record["total_transitions"] != cfg["total_steps"]
            ):
                raise ValueError(f"Incomplete study cell {folder}")
            data = json.loads((folder / "evaluation" / f"{step:09d}.json").read_text())
            if (
                data["eval_seed"],
                data["worlds_per_cohort"],
                data["episodes"],
                data["horizon"],
                data["history_retained"],
                data["step"],
            ) != (cfg["eval_seed"], cfg["eval_worlds"], DARKPOINT.episodes, DARKPOINT.horizon, True, step):
                raise ValueError(f"Evaluation protocol mismatch at {folder}")
            for cohort in ("ID", "OOD"):
                row = data["cohorts"][cohort]
                fingerprint = row["scenario_sha256"]
                if fingerprints.setdefault(cohort, fingerprint) != fingerprint:
                    raise ValueError(f"Unpaired {cohort} worlds at {folder}")
                values = curve(row, cfg["eval_worlds"], DARKPOINT.episodes)
                for i in range(DARKPOINT.episodes):
                    rows.append(
                        dict(
                            seed=seed,
                            arm=arm,
                            cohort=cohort,
                            episode=i + 1,
                            eval_seed=data["eval_seed"],
                            tasks=cfg["eval_worlds"],
                            horizon=DARKPOINT.horizon,
                            history_retained=True,
                            student_steps=step,
                            **{k: v[i] for k, v in values.items()},
                        )
                    )
    output = root / "paired_curves.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return output
