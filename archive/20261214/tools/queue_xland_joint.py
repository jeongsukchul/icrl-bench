"""Local V100 queue. Only launch on idle cards, skip finished checkpoints, retry once."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("runs/xland_joint")
JOBS = [(arm, s) for s in (42, 43, 44) for arm in ("direct", "fm", "gaussian", "det", "gmm", "direct_ip")]


def free(gpu):
    def query(kind, fields):
        return subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()

    name, used = query("gpu", "name,memory.used").split(",")
    return "V100" in name and int(used) < 200 and not query("compute-apps", "pid")


def queue(gpus, external, jobs=JOBS, report="report_xland_joint.py"):
    ROOT.mkdir(parents=True, exist_ok=True)
    handle = (ROOT / "queue.lock").open("w")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    live = {}
    attempts = {}
    while True:
        for job, (process, gpu, stage) in list(live.items()):
            result = process.poll()
            if result is not None:
                print(time.ctime(), "end", job, stage, gpu, result, flush=True)
                del live[job]
        external = {
            job: pid
            for job, pid in external.items()
            if Path(f"/proc/{pid}/cmdline").exists()
            and b"train_xland_joint.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
        }
        todo = []
        for arm, seed in jobs:
            d = ROOT / arm / str(seed)
            if (d / "OOD.npz").exists() and (d / "ID.npz").exists():
                continue
            if (arm, seed) in live or (arm, seed) in external:
                continue
            stage = "eval" if (d / "model.msgpack").exists() else "train"
            if attempts.get((arm, seed, stage), 0) < 2:
                todo.append((arm, seed, stage))
        if not (live or external or todo):
            break
        for gpu in gpus:
            if not todo:
                break
            if any(gpu == row[1] for row in live.values()) or not free(gpu):
                continue
            arm, seed, stage = todo.pop(0)
            key = arm, seed, stage
            attempts[key] = attempts.get(key, 0) + 1
            d = ROOT / arm / str(seed)
            d.mkdir(exist_ok=True, parents=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_PREALLOCATE="false")
            env.pop("JAX_PLATFORMS", None)
            with (d / f"{stage}.log").open("a") as f:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        f"tools/{stage}_xland_joint.py",
                        "--arm",
                        arm,
                        "--seed",
                        str(seed),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            live[arm, seed] = process, gpu, stage
            print(time.ctime(), "start", key, gpu, process.pid, flush=True)
        time.sleep(6)
    missing = [(m, s) for m, s in jobs if not (ROOT / m / str(s) / "OOD.npz").exists()]
    if missing:
        raise RuntimeError(missing)
    if report:
        subprocess.run([sys.executable, "tools/" + report], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", nargs="+", type=int, required=True)
    p.add_argument("--watch", nargs="*", default=[])
    p.add_argument("--skip-diagnostic", action="store_true")
    args = p.parse_args()
    if args.skip_diagnostic:
        from icrl_bench.learners.ppo.xland_joint import SKIP_ARMS

        queue(args.gpus, {}, [(m, s) for s in (42, 43, 44) for m in SKIP_ARMS], None)
        raise SystemExit
    queue(args.gpus, {(a, int(s)): int(pid) for a, s, pid in (val.split(",") for val in args.watch)})
