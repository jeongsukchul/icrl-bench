"""Run independent Python jobs on one assigned B200 or RTX PRO 4500. See docs/scared_speed.md."""

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def device_lock(uuid, blackwell_root):
    if not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to one assigned GPU UUID")
    if blackwell_root is None:
        if query("1", "uuid") != uuid or "B200" not in query(uuid, "name"):
            raise RuntimeError("Expected the assigned B200 GPU 1")
        return Path.home() / f".icrl-{uuid}.lock"
    index = int(query(uuid, "index"))
    if index not in range(4) or "4500" not in query(uuid, "name"):
        raise RuntimeError("Expected an assigned RTX PRO 4500 GPU 0–3")
    lock = blackwell_root / f"gpu-{index}.lock"
    if not lock.is_file():
        raise RuntimeError("Expected an existing project GPU lock")
    return lock


def check_hold(blackwell_root):
    if blackwell_root is None:
        return
    record = json.loads((blackwell_root / "resource_controls/gpu_holds.json").read_text())
    if any(
        "4500" in item["device_name_contains"] and time.time() < item["hold_until_unix"]
        for item in record["holds"]
    ):
        raise RuntimeError("RTX PRO 4500 allocation is on hold")


def complete(path):
    file = Path(path)
    return file.is_file() and json.loads(file.read_text()).get("completed") is True


def pending(jobs):
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Expected a nonempty list of jobs")
    names, results = set(), set()
    for job in jobs:
        name, dest, args = job["name"], Path(job["result"]).resolve(), job["args"]
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or name in names or dest in results:
            raise ValueError("Jobs require unique names and result files")
        if not isinstance(args, list) or not args or not all(isinstance(s, str) for s in args):
            raise ValueError("args must contain a Python entry point and its arguments")
        names.add(name)
        results.add(dest)
    return [job for job in jobs if not complete(job["result"])]


def query(uuid, field, kind="gpu"):
    return subprocess.check_output(
        ["nvidia-smi", "-i", uuid, f"--query-{kind}={field}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).strip()


def check_idle(uuid):
    for _ in range(2):
        if query(uuid, "pid", "compute-apps") or int(query(uuid, "memory.used")) >= 256:
            raise RuntimeError("GPU is occupied")
        if int(query(uuid, "utilization.gpu")) >= 5:
            raise RuntimeError("GPU is busy")
        time.sleep(1)


def control(env, command):
    for attempt in range(3):
        try:
            return (
                subprocess.check_output(
                    ["nvidia-cuda-mps-control"], env=env, input=command + "\n", text=True, timeout=15
                )
                .strip()
                .split()
            )
        except subprocess.CalledProcessError:
            if attempt == 2 or command == "quit":
                raise
            time.sleep(0.3)


@contextmanager
def environment(uuid, parallel):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CUDA_MPS_")}
    env.update(CUDA_VISIBLE_DEVICES=uuid, XLA_PYTHON_CLIENT_PREALLOCATE="false")
    if not parallel:
        yield env
        return
    with tempfile.TemporaryDirectory(prefix="icrl-mps-", dir="/tmp") as directory:
        for key, subdir in (("PIPE", "pipe"), ("LOG", "log")):
            path = Path(directory) / subdir
            path.mkdir(mode=0o700)
            env[f"CUDA_MPS_{key}_DIRECTORY"] = str(path)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True, timeout=15)
        try:
            time.sleep(1)
            yield env
        finally:
            control(env, "quit")
            for _ in range(20):
                if not query(uuid, "pid", "compute-apps"):
                    break
                time.sleep(0.5)
            else:
                raise RuntimeError("GPU still has compute processes after MPS shutdown")


def run_group(jobs, env, logs, save):
    processes = {}
    parallel = len(jobs) > 1
    cores = sorted(os.sched_getaffinity(0))
    failed = []
    confirmed = set()
    try:
        for index, job in enumerate(jobs):
            name = job["name"]
            command = [sys.executable, "-u", *job["args"]]
            if parallel and len(cores) >= 8 * len(jobs):
                cpus = ",".join(map(str, cores[8 * index : 8 * (index + 1)]))
                command = ["taskset", "-c", cpus, *command]
            with (logs / f"{name}.log").open("ab") as output:
                proc = subprocess.Popen(
                    command, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
                )
            processes[name] = proc
            save(
                name, "starting" if parallel else "running", pid=proc.pid, mode="mps" if parallel else "solo"
            )
        deadline = time.monotonic() + 180
        while processes:
            if parallel and time.monotonic() < deadline and not confirmed.issuperset(processes):
                try:
                    servers = control(env, "get_server_list")
                    clients = {
                        int(c)
                        for s in servers
                        if s.isdecimal()
                        for c in control(env, f"get_client_list {s}")
                        if c.isdecimal()
                    }
                except subprocess.SubprocessError as error:
                    print("MPS client check failed", error, flush=True)
                    clients = set()
                for name, proc in processes.items():
                    if proc.pid in clients and name not in confirmed:
                        confirmed.add(name)
                        save(name, "running", confirmed=True)

            for job in jobs:
                name = job["name"]
                proc = processes.get(name)
                if proc is None or proc.poll() is None:
                    continue
                del processes[name]
                valid = proc.returncode == 0 and complete(job["result"])
                if not valid or (parallel and name not in confirmed):
                    failed.append(name)
                state = "unverified" if valid and name in failed else ("done" if valid else "failed")
                save(name, state, exit_code=proc.returncode)
            if processes:
                time.sleep(1 if parallel and not confirmed.issuperset(processes) else 5)
    finally:
        # All children belong to this launcher. Never terminate a pre-existing GPU process.
        for proc in processes.values():
            if proc.poll() is None:
                proc.terminate()
        for proc in processes.values():
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--before", type=Path, help="Yield if the original queue reached this file")
    parser.add_argument("--require", type=Path, action="append", default=[])
    parser.add_argument(
        "--blackwell-root", type=Path, help="4500 project directory with shared locks and holds"
    )
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    limit = 2 if args.blackwell_root else 4
    jobs = json.loads(args.manifest.read_text())
    remaining = pending(jobs)
    if args.plan:
        for i in range(0, len(remaining), limit):
            group = remaining[i : i + limit]
            print("MPS" if len(group) > 1 else "solo", *(j["name"] for j in group))
        return
    if not remaining:
        return
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    lock_path = device_lock(uuid, args.blackwell_root)
    check_hold(args.blackwell_root)
    logs = args.status.parent
    logs.mkdir(parents=True, exist_ok=True)
    status = {j["name"]: {"state": "waiting"} for j in remaining}

    def save(name, state, **fields):
        status[name].update(state=state, time=time.time(), **fields)
        tmp = args.status.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2) + "\n")
        tmp.replace(args.status)
        print(name, state, fields, flush=True)

    def stop(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    failed = []
    with lock_path.open("a") as lock:
        print("waiting", uuid, flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.before and args.before.exists():
            print("Original queue already advanced")
            return
        if not all(complete(path) for path in args.require):
            raise RuntimeError("Required upstream result is missing")
        remaining = pending(jobs)
        for i in range(0, len(remaining), limit):
            group = remaining[i : i + limit]
            time.sleep(2)  # Let the previous context and utilization sample expire.
            check_hold(args.blackwell_root)
            check_idle(uuid)
            with environment(uuid, len(group) > 1) as env:
                failed.extend(run_group(group, env, logs, save))
    if failed:
        raise SystemExit(f"Failed or unverified jobs: {failed}")


if __name__ == "__main__":
    main()
