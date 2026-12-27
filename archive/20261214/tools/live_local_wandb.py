"""Watch active DarkPoint jobs and stream to this user's local W&B only."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from import_wandb_local import BASE, PROJECT, URL, local_api

from icrl_bench.tracking.live import describe, events, finished

HOME = BASE / "live"
KEY = Path.home() / ".config/icrl-bench/local-wandb.key"
ROOT = Path(__file__).resolve().parents[1]


def auth():
    if not KEY.exists():
        return None
    if KEY.stat().st_mode & 0o077:
        raise PermissionError("Expected a private local key file")
    key = KEY.read_text().strip()
    viewer = local_api(key)("{viewer {entity}}")["viewer"]
    if not viewer or not viewer.get("entity"):
        raise ValueError("Local W&B login required")
    return key, viewer["entity"]


def stream(folder, spec, target):
    key, entity = target
    for k in list(os.environ):
        if k.startswith("WANDB_"):
            del os.environ[k]
    os.environ.update(
        WANDB_BASE_URL=URL,
        WANDB_API_KEY=key,
        WANDB_ERROR_REPORTING="false",
        WANDB_CONSOLE="off",
        WANDB_DISABLE_GIT="true",
        WANDB_DISABLE_CODE="true",
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
    )
    import wandb

    if wandb.__version__.startswith("0.17."):
        wandb.require("core")
    stats = "x_disable_stats" if hasattr(wandb.Settings(), "x_disable_stats") else "_disable_stats"
    settings = wandb.Settings(base_url=URL, disable_git=True, **{stats: True})
    if settings.base_url.rstrip("/") != URL:
        raise RuntimeError("Local server required")
    with wandb.init(
        project=PROJECT,
        entity=entity,
        dir=str(HOME),
        mode="online",
        save_code=False,
        settings=settings,
        resume="allow",
        **spec,
    ) as run:
        if run.offline:
            raise RuntimeError("Local W&B unreachable")
        for group in ("train", "validation", "archive", "eval_ID", "eval_OOD", "ID", "OOD"):
            run.define_metric(
                group + "/*", step_metric="axis/" + ("episode" if group in ("ID", "OOD") else group)
            )
        print("live", run.url, flush=True)
        cursor = run.step
        last = None
        while True:
            log = folder / "metrics.jsonl"
            done = finished(folder)
            stamp = (log.stat().st_size if log.exists() else 0, done)
            if stamp != last:
                for i, data in enumerate(events(folder)):
                    if i >= cursor:
                        run.log(data, step=i, commit=True)
                        cursor = i + 1
                last = stamp
            if done:
                if not cursor:
                    raise RuntimeError("Empty event stream")
                break
            time.sleep(10)
    (HOME / (spec["id"] + ".done")).write_text(str(cursor))


def discover(roots, since):
    for root in roots:
        if not root.exists():
            continue
        for parent, dirs, files in os.walk(root):
            dirs[:] = [
                d
                for d in dirs
                if d not in ("scenarios", "replay", "tmp", "cache", "wandb", "jax_cache", "logs")
            ]
            if "metrics.jsonl" not in files:
                continue
            folder = Path(parent)
            study = folder.relative_to(root).parts[0] if root.name in ("runs", "mirror") else root.name
            if not study.lower().startswith(
                ("darkpoint", "paired_darkpoint", "teacher_dims", "crax_darkpoint")
            ):
                continue
            if (folder / "metrics.jsonl").stat().st_mtime < since:
                continue
            if not (folder / "config.json").is_file() and folder.parent.name != "evaluation":
                continue
            spec = describe(study, folder)
            if spec:
                yield folder, spec


def monitor(roots, since, check):
    children, after = {}, {}
    while True:
        for uid, proc in list(children.items()):
            if proc.poll() is not None:
                if proc.returncode:
                    print("retry", uid, proc.returncode, flush=True)
                    after[uid] = time.time() + 90
                del children[uid]
        try:
            target = auth()
            status = {
                "server": URL,
                "project": PROJECT,
                "authenticated": bool(target),
                "time": time.time(),
                "jobs": [],
            }
            if target:
                status["entity"] = target[1]
            seen = set()
            for folder, spec in discover(roots, since):
                uid = spec["id"]
                if uid in seen:
                    continue
                seen.add(uid)
                if check:
                    print(spec["name"], len(list(events(folder))), "events")
                state = "waiting" if not target else "pending"
                if (HOME / (uid + ".done")).exists():
                    state = "finished"
                elif uid in children:
                    state = "streaming"
                elif target and not check and after.get(uid, 0) <= time.time():
                    with (HOME / (uid + ".log")).open("a") as f:
                        children[uid] = subprocess.Popen(
                            [sys.executable, "-u", __file__, "--worker", str(folder), json.dumps(spec)],
                            stdout=f,
                            stderr=subprocess.STDOUT,
                            cwd=HOME,
                        )
                    state = "starting"
                    time.sleep(0.5)
                status["jobs"].append(dict(name=spec["name"], id=uid, state=state))
            if check:
                print("Local authenticated:", bool(target))
                return
            tmp = HOME / "status.tmp"
            tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2))
            tmp.replace(HOME / "status.json")
        except (Exception, SystemExit) as exc:
            if check:
                raise
            print("retrying local tracker:", type(exc).__name__, flush=True)
        time.sleep(15)


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, action="append", default=[])
    cli.add_argument("--since", type=float)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    HOME.mkdir(parents=True, exist_ok=True)
    if args.worker:
        folder, spec = args.worker
        stream(Path(folder), json.loads(spec), auth())
        return
    start = HOME / "since"
    if args.since is None and not start.exists():
        start.write_text(str(time.time() - 900))
    since = args.since if args.since is not None else float(start.read_text())
    with (HOME / "watch.lock").open("a") as lock:
        if not args.check:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor([ROOT / "runs", HOME / "mirror", *args.root], since, args.check)


if __name__ == "__main__":
    main()
