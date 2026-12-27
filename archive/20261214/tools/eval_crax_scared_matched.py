"""Evaluate the saved pure SCARED learner on the FM continuation's test suite."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter, sleep

ONLINE_UTD = 1600
METRICS = ("trial_return", "cost", "violation")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".pending.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def pin_snapshot(source, study, ledger):
    count = ledger["steps"]
    if (ledger["sampled_transitions"] != count * ONLINE_UTD or
            ledger["lane_slots"] != count or ledger["context_size"] != 0):
        raise RuntimeError("Unexpected SCARED training budget or privileged inputs")
    dest = study / "checkpoints" / f"{count:08d}"
    dest.mkdir(parents=True, exist_ok=True)
    weights = dest / "weights.msgpack"
    before = source / ledger["weights"]
    try:
        os.link(before, weights)
    except FileExistsError:
        pass
    except FileNotFoundError:
        return None  # The writer may have rotated the file after reading its receipt.
    pinned = {k: ledger[k] for k in ("steps", "updates", "rounds", "sampled_transitions",
                                      "seconds", "lane_slots", "encoder", "context_size", "weights")}
    pinned.update(checkpoint_sha256=hash_file(weights), baseline_seed=46,
                  source_config_sha256=hash_file(source / "config.json"))
    receipt = dest / "receipt.json"
    if receipt.exists():
        if read(receipt) != pinned:
            raise RuntimeError(f"Changed checkpoint at {count:,} steps")
    else:
        write(receipt, pinned)
    return receipt


def validate_config(source, fm):
    cfg = read(source / "config.json")
    if (cfg["method"], cfg["seed"], cfg["steps"], cfg["sample_cap"], cfg["worlds"], cfg["batch"]) != (
        "scared_b32", fm["seed"], fm["target_student_transitions_per_arm"],
        fm["gradient_presentations_target_per_arm"], fm["collection_worlds_per_round"], fm["scared_batch"]
    ):
        raise RuntimeError("Pure SCARED configuration differs from the registered online budget")
    model = cfg["settings"]
    if (model["episodes"] != fm["episodes"] or model["context_size"] != 0 or model["precomputed"] or
            model["encoder"] != "transformer" or not model["paper_optimizer"] or "resume_from" in cfg):
        raise RuntimeError("The baseline must be a pure SCARED run started from scratch")


def evaluate(source, fm_root, step):
    import jax
    import jax.numpy as jnp
    from flax.serialization import msgpack_restore

    import crax_multitask_posterior as posterior
    import run_crax_multitask_posterior as run
    from crax_native_point import configure_paper_model

    if jax.default_backend() != "gpu" or jax.local_device_count() != 1:
        raise RuntimeError("Allocate one GPU for the matched baseline evaluation")
    configure_paper_model()
    jax.config.update("jax_default_matmul_precision", "highest")
    fm = read(fm_root / "config.json")
    validate_config(source, fm)
    study = fm_root / "baseline_scared"
    snapshot = study / "checkpoints" / f"{step:08d}"
    receipt = read(snapshot / "receipt.json")
    weights = snapshot / "weights.msgpack"
    if (receipt["steps"] != step or receipt["checkpoint_sha256"] != hash_file(weights) or
            receipt["source_config_sha256"] != hash_file(source / "config.json")):
        raise RuntimeError("SCARED checkpoint lineage check failed")
    policy = msgpack_restore(weights.read_bytes())
    if int(policy["optimizer"]["count"]) != receipt["updates"]:
        raise RuntimeError("SCARED weight and optimizer step mismatch")
    params, spectral, normalizer = (jax.tree.map(jnp.asarray, policy[k]) for k in
                                     ("params", "spectral", "input_norm"))
    del policy
    environment = posterior.Protocol(fm["task"], fm["episodes"], fm["horizon"])
    collect = posterior.scared_collector(environment)
    witness = read(fm_root / "comparisons.json")[0]["metrics"]
    for cohort in ("ID", "OOD"):
        design, _ = run.common_design(environment, cohort, fm["eval_worlds"], fm["eval_seed"])
        if run.pack_scenario(design)["sha256"] != witness[cohort]["scenario_sha256"]:
            raise RuntimeError(f"{cohort} scenario draw differs from the FM test suite")

    def rollout(design, key):
        return collect(params, spectral, normalizer, *design, key)[1]

    started = perf_counter()
    scores = run.evaluation(environment, rollout, fm["eval_worlds"], fm["eval_seed"])
    for name, row in scores.items():
        if row["scenario_sha256"] != witness[name]["scenario_sha256"]:
            raise RuntimeError(f"Unpaired {name} baseline score")
    elapsed = perf_counter() - started
    entry = dict(method="scared", training=receipt, device=jax.devices()[0].device_kind,
                 eval_seed=fm["eval_seed"], eval_worlds=fm["eval_worlds"],
                 episodes=environment.K, horizon=environment.H, seconds=elapsed, metrics=scores)
    write(study / "evaluation" / f"{step:08d}.json", entry)
    print(step, {c: {k: v[k] for k in METRICS} for c, v in scores.items()}, flush=True)


def matched_tables(fm_root, checkpoints):
    import numpy as np

    study = fm_root / "baseline_scared"
    arm_names = ("control", "interaction_predictor")
    for step in checkpoints:
        out = study / "comparisons" / f"{step:08d}.json"
        pure = study / "evaluation" / f"{step:08d}.json"
        eval_dir = fm_root / "evaluation" / f"{step:08d}"
        pair = eval_dir / "comparison.json"
        if out.exists() or not pure.exists() or not pair.exists():
            continue
        heldout = read(pure)
        group = read(pair)
        cfg = read(fm_root / "config.json")
        if (heldout["training"]["steps"] != group["student_transitions"] or
                heldout["training"]["sampled_transitions"] != group["gradient_presentations"] or
                heldout["eval_seed"] != cfg["eval_seed"] or
                heldout["eval_worlds"] != group["eval_worlds"]):
            raise RuntimeError(f"Baseline and FM have different evaluation or training budgets at {step}")
        fm_scores = {}
        for name in arm_names:
            raw = read(eval_dir / name / "evaluation.json")
            if (raw["eval_seed"], raw["eval_worlds"]) != (heldout["eval_seed"], heldout["eval_worlds"]):
                raise RuntimeError("Mismatched FM evaluation protocol")
            fm_scores[name] = raw["metrics"]
        cohorts = {}
        n = heldout["eval_worlds"]
        for cohort, baseline in heldout["metrics"].items():
            rows = {name: fm_scores[name][cohort] for name in arm_names}
            if any(r["scenario_sha256"] != baseline["scenario_sha256"] for r in rows.values()):
                raise RuntimeError("Three-way comparison requires identical scenario fingerprints")
            rng = np.random.default_rng([heldout["eval_seed"], cohort == "OOD"])
            indices = rng.integers(n, size=(10000, n))
            diffs = {}
            for name, row in rows.items():
                diffs[name] = {}
                for metric in METRICS:
                    delta = (np.asarray(row["by_trial"][metric])
                             - np.asarray(baseline["by_trial"][metric]))
                    if delta.shape != (n,):
                        raise RuntimeError("Paired confidence intervals use task-world observations")
                    diffs[name][metric] = dict(mean=float(delta.mean()),
                                               ci95=np.quantile(delta[indices].mean(1), [.025, .975]).tolist())
            cohorts[cohort] = dict(
                scenario_sha256=baseline["scenario_sha256"],
                method={name: {k: row[k] for k in METRICS}
                        for name, row in dict(scared=baseline, **rows).items()},
                fm_minus_scared=diffs,
            )
        write(out, dict(student_transitions=step, gradient_presentations=group["gradient_presentations"],
                        training_seed=heldout["training"]["baseline_seed"],
                        eval_seed=heldout["eval_seed"], eval_worlds=n, metrics=cohorts))
        print(f"Three-way comparison complete at {step:,} online transitions.", flush=True)


def idle(uuid):
    query = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                     "--format=csv,noheader,nounits"], text=True)
    if uuid in [s.strip() for s in query.splitlines()]:
        return False
    query = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=memory.used",
                                     "--format=csv,noheader,nounits"], text=True)
    return int(query.strip()) < 128


def observe(args):
    import fcntl
    fm_root = args.fm_root
    study = fm_root / "baseline_scared"
    study.mkdir(parents=True, exist_ok=True)
    with (study / "observer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fm = read(fm_root / "config.json")
        validate_config(args.source, fm)
        targets = set(args.targets)
        if not targets.issubset(fm["eval_transition_counts"]):
            raise RuntimeError("Requested snapshots must be registered FM evaluation milestones")
        process = None
        attempts = {}
        while True:
            ledger = read(args.source / "checkpoint.json")
            pinned = sorted((study / "checkpoints").glob("*/receipt.json"))
            if ledger["steps"] in targets or not pinned:
                pin_snapshot(args.source, study, ledger)
                pinned = sorted((study / "checkpoints").glob("*/receipt.json"))
            captured = [int(p.parent.name) for p in pinned]
            evaluated = [int(p.stem) for p in sorted((study / "evaluation").glob("*.json"))]
            matched_tables(fm_root, sorted(targets))
            matched = [int(p.stem) for p in sorted((study / "comparisons").glob("*.json"))]
            if process is not None and process.poll() is not None:
                print(f"SCARED evaluation exited with code {process.returncode}", flush=True)
                process = None
            pending = [s for s in captured if s not in evaluated and attempts.get(s, 0) < 2]
            if process is None and pending and idle(args.gpu):
                step = pending[0]
                attempts[step] = attempts.get(step, 0) + 1
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, XLA_PYTHON_CLIENT_PREALLOCATE="false")
                process = subprocess.Popen(
                    [sys.executable, "-u", __file__, "--source", str(args.source), "--fm-root",
                     str(fm_root), "--evaluate", str(step)], env=env)
                print(f"Start SCARED evaluation of {step:,} transitions, PID {process.pid}", flush=True)
            stage = "complete" if targets.issubset(matched) else "watching"
            write(study / "status.json", dict(stage=stage, train_transitions=ledger["steps"],
                        presentations=ledger["sampled_transitions"], rounds=ledger["rounds"],
                        targets=sorted(targets), checkpoints=captured, evaluated=evaluated,
                        matched=matched, evaluating=process is not None,
                        missed=[s for s in sorted(targets) if s < ledger["steps"] and s not in captured]))
            if stage == "complete":
                return
            sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--fm-root", type=Path, required=True)
    parser.add_argument("--evaluate", type=int)
    parser.add_argument("--gpu")
    parser.add_argument("--targets", nargs="+", type=int, default=[8_000_000, 9_000_000, 10_000_000])
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.source, args.fm_root, args.evaluate)
    else:
        if not args.gpu:
            parser.error("The snapshot observer requires an available evaluation GPU")
        observe(args)
