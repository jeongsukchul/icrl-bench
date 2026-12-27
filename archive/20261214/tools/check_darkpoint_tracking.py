"""Check the current DarkPoint export against raw trials. No W&B login or training imports."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from icrl_bench.evaluation.paired_darkpoint import curve
from icrl_bench.tracking.labels import DARKPOINT, MULTIMODAL, run_labels

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/offline"


def key(run):
    return run["study"], run["method"], run["seed"]


def check_standard(run, split, worlds):
    cfg = run["config"]
    step = cfg[split + "_checkpoint"] - cfg["total_transitions"] + cfg["student_transitions"]
    file = ROOT / run["source"] / "evaluation" / f"{step:09d}.json"
    data = json.loads(file.read_text())
    cohort = data["cohorts"][split]
    meta = ("eval_seed", "episodes", "horizon", "history_retained", "worlds_per_cohort", "step")
    expected = (cfg["eval_seed"], cfg["K"], cfg["H"], cfg["history_retained"], cfg[split + "_tasks"], step)
    if tuple(data[k] for k in meta) != expected:
        raise ValueError(f"Evaluation protocol mismatch in {file}")
    fingerprint = cohort["scenario_sha256"]
    if worlds.setdefault((run["study"], split, *expected[:-1]), fingerprint) != fingerprint:
        raise ValueError(f"Unpaired {split} scenarios in {file}")
    curve(cohort, cfg[split + "_tasks"], cfg["K"])
    trial = cohort["by_trial"]
    r, c, b = (np.asarray(trial[k]) for k in ("episode_return", "episode_cost", "initial_budget"))
    return np.stack([r, c, c > b[:, None]], axis=-1).mean(0)


def controlled_trials(file):
    # The older controls export averages estimator seeds. Fixed controls have no seed.
    aggregate = file.parent.name == "controls"
    totals = defaultdict(Counter)
    with file.open() as stream:
        for row in csv.DictReader(stream):
            seed = "aggregate" if aggregate else row.get("estimator_seed", row.get("seed"))
            ident = row["method"], seed, row["modes"], row["split"], int(row["k"])
            stats = totals[ident]
            cost = float(row["cost"])
            breach = cost > float(row["budget"])
            if breach != bool(float(row["violation"])):
                raise ValueError(f"Inconsistent per-episode budget in {file} at {ident}")
            stats["count"] += 1
            stats["return"] += float(row.get("return", row.get("reward")))
            stats["cost"] += cost
            stats["violation"] += breach
    return totals


def main():
    rows = json.loads((OUT / "index.json").read_text())
    runs = {key(r): r for r in rows if r["labels"]["task"] in (DARKPOINT, MULTIMODAL)}
    if not runs or len(runs) != sum(r["labels"]["task"] in (DARKPOINT, MULTIMODAL) for r in rows):
        raise ValueError("Missing DarkPoint runs or duplicate study, method and seed")
    metrics = defaultdict(list)
    fields = ("return", "cost", "violation")
    with (OUT / "metrics.csv").open() as stream:
        for row in csv.DictReader(stream):
            if key(row) in runs and row["group"] in ("ID", "OOD"):
                metrics[key(row), row["group"]].append([float(row[k]) for k in fields])
    worlds, tables = {}, {}
    checked = Counter()
    for ident, run in runs.items():
        labels = run_labels(run)
        if labels != run["labels"] or not run["wandb"] or not (OUT / run["wandb"]).is_file():
            raise ValueError(f"Refresh the offline export for {ident}")
        if labels["job_type"] == "posterior-fit":
            continue
        for split in ("ID", "OOD"):
            if labels["task"] == DARKPOINT:
                expected = check_standard(run, split, worlds)
            else:
                path = (ROOT / run["source"]).with_name("trials.csv")
                if path not in tables:
                    tables[path] = controlled_trials(path)
                mode = run["study"].rsplit(" · M", 1)[1]
                expected = []
                for k in range(1, run["config"]["K"] + 1):
                    stat = tables[path][run["method"], run["seed"], mode, split, k]
                    if not stat["count"] or stat["count"] % run["config"]["tasks"]:
                        raise ValueError(f"Missing trials for {ident}, {split}, k={k}")
                    expected.append([stat[f] / stat["count"] for f in fields])
            np.testing.assert_allclose(metrics[ident, split], expected, atol=1e-5, err_msg=str(ident))
            checked[labels["task"], split] += 1
    print(f"Checked {len(runs)} run labels. Verified return, cost and violation curves:", dict(checked))


if __name__ == "__main__":
    main()
