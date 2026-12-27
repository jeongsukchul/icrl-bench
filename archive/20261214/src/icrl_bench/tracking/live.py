"""Translate append-only DarkPoint logs into a stable W&B stream. No JAX imports."""

import hashlib
import json
import math

from icrl_bench.tracking.records import episodes, read, record


def describe(study, folder):
    cfg = read(folder / "config.json")
    evaluation = folder.parent.name == "evaluation"
    parent = folder.parent.parent if evaluation or folder.parent.name == "models" else folder.parent
    teacher = read(parent / "teacher/config.json")
    cfg = {**teacher, **cfg}
    if evaluation:
        ev = read(folder / "result.json")
        if not ev.get("completed"):
            return None
        cfg.update(eval_seed=ev["protocol"]["seed"], eval_worlds=ev["protocol"]["worlds"])
        trial = ev["metrics"]["ID"]["by_trial"]["episode_return"]
        cfg["K"] = len(trial[0])
        cfg["history_retained"] = folder.name != "teacher"
    cfg.setdefault("K", cfg.get("episodes", 20))
    cfg.setdefault("H", cfg.get("horizon", 75))
    if parent.name.startswith("z") and parent.name[1:].isdigit():
        cfg["latent_dim"] = int(parent.name[1:])
    else:
        d = cfg.get("settings", {}).get("latent_dim", cfg.get("settings", {}).get("context_size"))
        if d:
            cfg.setdefault("latent_dim", d)
    job = (
        "evaluation"
        if evaluation
        else "posterior-fit"
        if folder.parent.name == "models"
        else folder.name
        if folder.name in ("teacher", "archive")
        else "scared"
    )
    method = cfg.get("latent_input") or cfg.get("arm") or folder.name
    seed = cfg.get("seed", "fixed")
    if not cfg.get("task") and job == "scared" and not study.startswith("darkpoint"):
        return None
    if cfg.get("task", "darkpoint").lower() != "darkpoint":
        return None
    run = record(study, method, seed, folder, cfg)
    # Exclude absolute paths and environment variables from uploads.
    meta = dict(run["config"], task="DarkPoint", method=method, seed=seed, study=study, job=job)
    dims = f" · z{meta['latent_dim']}" if meta.get("latent_dim") else ""
    label = f"{study} · {job} · {method}{dims}"
    ident = json.dumps([study, str(folder.relative_to(parent)), meta], sort_keys=True)
    uid = "live" + hashlib.sha256(ident.encode()).hexdigest()[:20]
    return dict(
        id=uid,
        config=meta,
        group=label,
        name=f"{label} · seed {seed}",
        job_type=job,
        tags=["source=live", "task=DarkPoint", f"study={study}", f"method={method}", f"seed={seed}"],
    )


def scalars(raw):
    result = {}
    for k, v in raw.items():
        if type(v) in (int, float) and math.isfinite(v):
            result[k] = v
        elif k in ("loss", "multipliers") and isinstance(v, list):
            result.update(
                {f"{k}_{i}": x for i, x in enumerate(v) if type(x) in (int, float) and math.isfinite(x)}
            )
    return result


def event(row, prep):
    stage = row.get("stage")
    if stage == "evaluation":
        split = row.get("cohort")
        if split not in ("ID", "OOD"):
            return {}
        group = "eval_" + split
        axis = row.get("step", row.get("steps", 0)) + prep
    elif stage in ("training", "fit", "archive", "validation", "learning", "collected"):
        group = {"archive": "archive", "validation": "validation"}.get(stage, "train")
        axis = row.get("total_interactions", row.get("steps", row.get("updates", row.get("epoch"))))
    else:
        return {}
    if axis is None:
        return {}
    data = scalars(row)
    if "trial_return" in data:
        data["return_sum"] = data.pop("trial_return")
    out = {f"{group}/{k}": v for k, v in data.items()}
    out[f"axis/{group}"] = axis
    if row.get("validation"):
        out.update({"validation/" + k: v for k, v in scalars(row["validation"]).items()})
        out["axis/validation"] = axis
    return out


def finished(folder):
    if folder.parent.name == "evaluation":
        return read(folder / "result.json").get("completed", False)
    return any(read(folder / name).get("completed", False) for name in ("complete.json", "fit.json"))


def final_curves(folder):
    if folder.parent.name == "evaluation":
        ev = read(folder / "result.json")
    else:
        files = sorted(
            (p for p in (folder / "evaluation").glob("*.json") if p.stem.isdigit()), key=lambda p: int(p.stem)
        )
        if not files:
            return []
        ev = read(files[-1])
    rows = {}
    for split, block in ev.get("cohorts", ev.get("metrics", {})).items():
        if split not in ("ID", "OOD") or "by_trial" not in block:
            continue
        t = block["by_trial"]
        curve = {"config": {"K": len(t["episode_return"][0])}, "axes": {}, "series": {}}
        episodes(curve, split, t["episode_return"], t["episode_cost"], t["initial_budget"])
        for pt in curve["series"][split]:
            k = pt["x"]
            rows.setdefault(k, {"axis/episode": k}).update(
                {f"{split}/{key}": v for key, v in pt.items() if key != "x"}
            )
    return list(rows.values())


def events(folder):
    cfg = read(folder / "config.json")
    prep = cfg.get("total_transitions", 0) - cfg.get("student_transitions", cfg.get("total_transitions", 0))
    path = folder / "metrics.jsonl"
    if path.exists():
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break
            if line.strip():
                row = event(json.loads(line), prep)
                if row:
                    yield row
    if finished(folder):
        yield from final_curves(folder)
