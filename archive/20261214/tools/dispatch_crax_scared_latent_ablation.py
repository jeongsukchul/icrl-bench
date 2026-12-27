"""Schedule paired DarkPoint SCARED runs on unoccupied V100s."""

import argparse
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep, time

from dispatch_crax_multitask import atomic, gpu_inventory
from report_crax_scared_latent_ablation import report


def alive(pid, folder):
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        scripts = (b"/run_crax_scared_latent_ablation.py", b"/run_crax_safe_ad.py")
        return os.fsencode(folder) in args and any(arg.endswith(scripts) for arg in args)
    except OSError:
        return False


def launch(args, folder, gpu, seed, width, representation, attempt):
    code = args.root / "code"
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES=gpu, JAX_PLATFORMS="cuda,cpu",
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
        JAX_COMPILATION_CACHE_DIR=str(args.root / "jax_cache"),
        PYTHONPATH=os.pathsep.join(map(str, (code / "tools", code / "src", args.crax))),
        WANDB_MODE="disabled", PYTHONDONTWRITEBYTECODE="1",
    )
    if representation == "safe_ad":
        env["PYTHONPATH"] = os.pathsep.join(map(str, (code / "tools", code / "src",
                                                     args.safe_ad_runtime / "vendor", args.safe_ad_runtime / "python")))
        cudnn = str(args.safe_ad_runtime / "python/nvidia/cudnn/lib")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (cudnn, env.get("LD_LIBRARY_PATH"))))
        teacher = json.loads((args.source / "teacher/fit.json").read_text())
        archive = json.loads((args.source / "archive/fit.json").read_text())
        prep = teacher["steps"] + teacher.get("validation_steps", 0) + archive["steps"]
        command = [
            args.python, "-u", str(code / "tools/run_crax_safe_ad.py"), "--task", "darkpoint", "--matched-darkpoint",
            "--run-dir", str(folder), "--seed", str(seed), "--total-steps", str(args.total_steps),
            "--expert-steps", "2000000", "--expert-envs", "128", "--demo-worlds", "20000",
            "--presentations", str(64 * (args.total_steps - prep)), "--batch-size", "32", "--embedding-dim", "64",
            "--model-dim", "64", "--layers", "4", "--eval-seed", "2026121001", "--eval-worlds", "32",
        ]
    else:
        command = [
            args.python, "-u", str(code / "tools/run_crax_scared_latent_ablation.py"), "--source", str(args.source),
            "--output", str(folder), "--seed", str(seed), "--head-width", str(width),
            "--latent-input", representation, "--total-steps", str(args.total_steps),
        ]
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"attempt-{attempt}.log").open("a", encoding="utf-8") as log:
        log.write(json.dumps(command) + "\n")
        log.flush()
        return subprocess.Popen(command, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--crax", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--total-steps", type=int, default=12_000_000)
    parser.add_argument("--max-gpus", type=int, default=2)
    parser.add_argument("--safe-ad-runtime", type=Path, help="Enrol three matched Safe AD runs with this runtime")
    args = parser.parse_args()
    if min(args.max_gpus, args.total_steps) < 1:
        parser.error("Positive GPU and data limits are required")
    args.root, args.source, args.crax = (p.resolve() for p in (args.root, args.source, args.crax))
    if args.safe_ad_runtime is not None:
        args.safe_ad_runtime = args.safe_ad_runtime.resolve()
    cells = {}
    for seed in (42, 43, 44):
        for width, name in product((64, 128), ("history", "mean", "sample")):
            cells[f"seed_{seed}/head_{width}/{name}"] = (seed, width, name)
        if args.safe_ad_runtime is not None:
            cells[f"seed_{seed}/safe_ad"] = (seed, None, "safe_ad")
    with (args.root / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, cells)


def run(args, cells):
    status_path = args.root / "dispatch.json"
    if status_path.exists():
        previous = json.loads(status_path.read_text())["jobs"]
    else:
        previous = {}
    state = {name: previous.get(name, {"state": "queued", "attempts": 0}) for name in cells}
    live = {}
    idle_since = {}
    reported = set()
    while True:
        now = monotonic()
        finished = set()
        for name in cells:
            row, folder = state[name], args.root / name
            if (folder / "complete.json").is_file():
                row["state"] = "complete"
                child = live.pop(name, None)
                if child is not None:
                    child.poll()
                finished.add(name)
            elif row["state"] == "running":
                child = live.get(name)
                running = child.poll() is None if child is not None else alive(row["pid"], folder)
                if not running:
                    live.pop(name, None)
                    row["state"] = "failed" if row["attempts"] >= 2 else "queued"
                    print(f"{row['state']} {name} after attempt {row['attempts']}", flush=True)
        if finished and finished != reported:
            report(args.root, finished)
            reported = finished
        ready = [name for name in cells if state[name]["state"] == "queued"]
        running = sum(row["state"] == "running" for row in state.values())
        free_gib = shutil.disk_usage(args.root).free / 1024**3
        try:
            inventory = gpu_inventory()
        except (subprocess.SubprocessError, ValueError) as error:
            print(f"GPU inventory unavailable: {error}", flush=True)
            inventory = {}
        idle = {key for key, gpu in inventory.items() if gpu["idle"] and gpu["name"] == "Tesla V100-SXM2-32GB"}
        idle_since = {key: idle_since.get(key, now) for key in idle}
        available = sorted((key for key in idle if now - idle_since[key] >= 30), key=lambda key: inventory[key]["index"])
        if free_gib >= 20:
            for name, gpu in zip(ready, available[:max(0, args.max_gpus - running)]):
                if not gpu_inventory().get(gpu, {}).get("idle"):
                    continue
                row = state[name]
                attempt = row["attempts"] + 1
                child = launch(args, args.root / name, gpu, *cells[name], attempt)
                live[name] = child
                row.update(attempts=attempt, state="running", pid=child.pid, device=gpu, started_unix=time())
                idle_since.pop(gpu, None)
                print(f"Started {name} on V100 {inventory[gpu]['index']}, PID {child.pid}", flush=True)
        counts = {tag: sum(row["state"] == tag for row in state.values())
                  for tag in ("queued", "running", "complete", "failed")}
        atomic(status_path, dict(updated_unix=time(), counts=counts, free_gib=free_gib,
                                 idle_v100=[inventory[key]["index"] for key in idle], jobs=state))
        if not (counts["queued"] or counts["running"]):
            print(f"Study finished with {counts['complete']} completed and {counts['failed']} failed", flush=True)
            return
        sleep(30)


if __name__ == "__main__":
    main()
