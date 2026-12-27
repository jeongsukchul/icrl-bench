"""Publish only complete per-method streams, verify using the existing local W&B client."""

import sys, os, time, json, hashlib
import numpy as np
from pathlib import Path

ROOT = Path(os.environ["ROOT"])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "safe_icrl/darkpoint"))
import publish as mirror

mirror.ROOT = ROOT
mirror.DEST = ROOT / "reports/wandb"
mirror.DEST.mkdir(exist_ok=True)
METHODS = ("full_point", "full_gaussian", "full_fm", "axis_point", "axis_gaussian", "axis_fm")


def meta(seed, method, job, rows):
    diag = job == "diagnostic"
    exp = "E12" if diag else "E11"
    suite = "Alchemy-Switch-1217" if diag else "Alchemy-Teacher-1217"
    slug = method.replace("_", "")
    t, h = method.split("_")
    tag = "full_gaussian" if not diag else method
    cfg = dict(
        experiment_id=exp,
        environment="Symbolic Alchemy",
        seed=seed,
        teacher=t,
        teacher_seed=12384 + seed,
        estimator=h,
        method=method,
        baseline=tag,
        comparison_suite=suite,
        comparison_variable="intervention" if diag else "teacher, estimator",
        attempt=1,
        eval_seed=2026122011,
        training_budget=2048000,
        latent_dim=32,
        ppo_updates=200,
        particles=16,
        nfe=16 if h == "fm" else 0,
        evaluation_protocol="K10 H2 history retained, 48 maps x 32 draws per split & initial support, no budget",
        cost_defined=False,
        primary_level=48 if diag else 8,
        data_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest(),
    )
    return dict(
        name=f"{exp} · {method} · s{seed}",
        group=exp + " · " + ("Alchemy switches" if diag else "Alchemy teacher"),
        config=cfg,
        job_type=job,
        id=f"alch1217{exp.lower()}{job}{slug}{seed}",
        tags=["icrl-comparison", "alchemy", exp, h, t, "compare-fm-gaussian" if h != "point" else "point"],
    )


def train(folder):
    for _ in range(180):
        if (folder / "trained").exists():
            break
        time.sleep(3)
    assert (folder / "trained").exists()
    records = [json.loads(v) for v in (folder / "train.jsonl").read_text().splitlines()]
    assert len(records) == 200 and records[-1]["decisions"] == 1024000
    logs = []
    for i in range(6):
        rows = []
        for row in records:
            vals = dict(zip(["pg", "vf", "aux", "entropy", "kl"], row["loss"][i]))
            rows.append(
                {
                    "train/updates": row["i"],
                    "train/transitions": 2 * row["decisions"],
                    "train/return": row["r"][i],
                    **{"train/" + k: v for k, v in vals.items()},
                }
            )
        logs.append(rows)
    return logs


def evaluation(folder, job):
    a = np.load(folder / "eval.npz")
    modes = list(a["modes"])
    logs = []
    for i in range(6):
        rows = []
        for k in range(10):
            row = {}
            for j, sp in enumerate(["ID", "OOD"]):
                row[sp + "/episode"] = k + 1
                for l, level in enumerate((8, 48)):
                    for ix, mode in enumerate(modes):
                        if (job == "eval" and mode not in ("ppo", "bc")) or (job == "diagnostic" and mode == "bc"):
                            continue
                        if mode in ("fixed5", "resolved", "swap5") and i % 3 == 0:
                            continue
                        v = a["reward"][ix, i, j, l].astype(float)
                        for key, val in [
                            ("return", v[..., k].mean()),
                            ("cumulative_return", v[..., : k + 1].sum(-1).mean()),
                            ("success_pct", 100 * (v[..., k] == 15).mean()),
                        ]:
                            row[f"{sp}/{mode}_{level}_{key}"] = float(val)
                            if job == "eval" and mode == "ppo" and level == 8:
                                row[f"{sp}/{key}"] = float(val)
            rows.append(row)
        logs.append(rows)
    return logs


if __name__ == "__main__":
    seed = int(sys.argv[1])
    folder = ROOT / "out" / str(seed)
    client = mirror.connect()
    client[0].require("core")
    for job in sys.argv[2:]:
        logs = train(folder) if job == "train" else evaluation(folder, job)
        for method, rows in zip(METHODS, logs):
            mirror.publish(client, meta(seed, method, job, rows), rows)
