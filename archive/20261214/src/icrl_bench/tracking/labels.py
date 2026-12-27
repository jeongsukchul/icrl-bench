"""W&B comparison keys shared by the run index and the offline writer."""

import hashlib
import json

from icrl_bench.tasks import XLAND

# Checkpoint progress and execution hardware are observations, not study settings.
_RUNTIME = {"seed", "device", "ID_checkpoint", "OOD_checkpoint"}
DARKPOINT = "DarkPoint"
MULTIMODAL = "DarkPoint-Multimodal"


def _experiment(run):
    study, method = run["study"], run["method"]
    protocol = run.get("protocol", {})
    if protocol.get("suite") == "multimodal" or study.startswith(
        ("darkpoint_decision", "experiment_c", "darkpoint_multimodal")
    ):
        task = MULTIMODAL
        job = "posterior-fit" if study.endswith(" · fit") else "evaluation"
    elif study.startswith("xland"):
        task = XLAND.name
        if study == "xland_posterior":
            job = "posterior-fit"
        elif method == "fm_mix16":
            job = "evaluation"
        else:
            job = "ppo"
    elif study.startswith(("darkpoint", "paired_darkpoint")) or protocol.get("suite") == "standard":
        task = DARKPOINT
        job = "posterior-fit" if study.endswith(" · fit") else "scared"
    else:
        task = run["config"].get("task", study)
        job = "experiment"
    return task, job


def run_labels(run):
    """Keep evaluation/noise seeds fixed. Only the replicate seed varies within a group."""
    task, job = _experiment(run)
    study, method, seed = run["study"], run["method"], str(run["seed"])
    cfg = run["config"]
    excluded = _RUNTIME.copy()
    if study == "xland_posterior":
        # Realized length of each seed's demonstration dataset. Fit budget is updates.
        excluded.add("train_steps")
    protocol = {**run.get("protocol", {}), **{k: v for k, v in cfg.items() if k not in excluded}}
    role = (
        seed
        if seed in ("fixed", "aggregate")
        else ("estimator" if task == MULTIMODAL or job == "posterior-fit" else "training")
    )
    raw = json.dumps([task, study, method, role, protocol], sort_keys=True, allow_nan=False)
    signature = hashlib.sha256(raw.encode()).hexdigest()[:10]
    label = study.removeprefix("darkpoint_").removeprefix("xland_")
    title = f"{task} · {label} · {method}"
    suffix = {"fixed": "fixed control", "aggregate": "aggregate"}.get(seed, f"seed {seed}")
    group = f"{title} · {signature}"
    tags = [f"task={task}", f"study={study}", f"method={method}", f"job={job}", f"seed_role={role}"]
    if task in (DARKPOINT, MULTIMODAL):
        suite = "multimodal" if task == MULTIMODAL else "standard"
        tags.extend([f"suite={suite}", "snapshot=current"])
        if job == "scared" and "readout" in cfg:
            if cfg["readout"] == "zero":
                inputs = "history"
            elif cfg["readout"] == "set":
                inputs = "public+set"
            else:
                inputs = "public+z" if cfg.get("explicit") else "history+z"
            tags.append(f"policy_input={inputs}")
            if cfg["readout"] != "zero":
                tags.extend(f"{k}={cfg[k]}" for k in ("hold", "nfe", "temperature") if k in cfg)
    if role not in ("fixed", "aggregate"):
        tags.append(f"seed={seed}")
    for key in ("estimator", "readout", "particles", "K", "H", "eval_seed", "latent_dim"):
        if key in cfg:
            tags.append(f"{key}={cfg[key]}")
    modes = study.rpartition(" · M")[2]
    if task == MULTIMODAL and modes.isdigit():
        tags.append("modes=" + modes)
    return dict(
        name=f"{title} · {suffix}",
        group=group,
        job_type=job,
        tags=tags,
        task=task,
        seed_role=role,
        protocol_id=signature,
    )


def racing_settings(recipe, seed, updates):
    """Defaults for the live F1TENTH logger. Honor explicitly configured W&B options."""
    settings = {k: v for k, v in recipe["wandb"].items() if k != "enabled"}
    track = recipe.get("environment", {}).get("map", "default")
    algorithm = recipe.get("algorithm", "ppo_lag")
    sampler = recipe.get("ppo", {}).get("sampler", "default")
    protocol = {k: v for k, v in recipe.items() if k not in ("wandb", "seed")}
    protocol["updates"] = updates
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True, default=str).encode()).hexdigest()[:10]
    title = f"F1TENTH · {track} · {algorithm} · {sampler}"
    settings.setdefault("group", f"{title} · {signature}")
    settings.setdefault("name", f"{title} · seed {seed}")
    settings.setdefault("job_type", algorithm)
    tags = ["task=F1TENTH", f"map={track}", f"method={algorithm}", f"sampler={sampler}", f"seed={seed}"]
    settings["tags"] = list(dict.fromkeys([*(settings.get("tags") or []), *tags]))
    return settings
