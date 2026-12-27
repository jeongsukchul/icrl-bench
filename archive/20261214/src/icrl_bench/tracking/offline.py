"""Export immutable, content-addressed W&B snapshots without touching a training process."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

from icrl_bench.tracking.labels import DARKPOINT, MULTIMODAL, run_labels
from icrl_bench.tracking.records import RunRecord, collect, darkpoint_study, read


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def fingerprint(run, project):
    # Preserve IDs of runs exported before comparison metadata was added.
    payload = json.dumps(
        [project, {k: v for k, v in run.items() if k != "protocol"}], sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def snapshot_key(run, project):
    # Metadata changes require a fresh local stream while keeping its original W&B ID.
    uid = fingerprint(run, project)
    style = json.dumps(run_labels(run), sort_keys=True)
    return uid + "-" + hashlib.sha256(style.encode()).hexdigest()[:12]


def events(run: RunRecord):
    # Each plot uses an independent axis. The W&B internal step only orders records.
    stream = {}
    for group, rows in run["series"].items():
        axis = run["axes"][group]
        for row in rows:
            x = row["x"]
            target = stream.setdefault((axis, x), {"axis/" + axis: x})
            target.update({group + "/" + k: v for k, v in row.items() if k != "x"})
    # Some training logs and their checkpoint evaluations share one x-axis.
    return [stream[pair] for pair in sorted(stream)]


def write_wandb(run, project, root, uid):
    import wandb

    if wandb.__version__.startswith("0.17."):
        wandb.require("core")
    labels = run_labels(run)
    cfg = {
        **run.get("protocol", {}),
        **run["config"],
        "study": run["study"],
        "method": run["method"],
        "seed": run["seed"],
        **{k: labels[k] for k in ("task", "seed_role", "protocol_id")},
    }
    stats_key = "x_disable_stats" if hasattr(wandb.Settings(), "x_disable_stats") else "_disable_stats"
    settings = wandb.Settings(disable_git=True, **{stats_key: True})
    with wandb.init(
        project=project,
        group=labels["group"],
        name=labels["name"],
        tags=labels["tags"],
        job_type=labels["job_type"],
        id=uid,
        dir=str(root),
        config=cfg,
        settings=settings,
        save_code=False,
        mode="offline",
        reinit=True,
    ) as wb:
        if not wb.offline:
            raise RuntimeError("Offline logging required")
        for group, axis in run["axes"].items():
            wb.define_metric(group + "/*", step_metric="axis/" + axis)
        for event in events(run):
            wb.log(event)
        folder = Path(wb.dir).parent
    blob = folder / f"run-{uid}.wandb"
    # The SDK service writes out-of-process. Visibility can lag on shared storage.
    for _ in range(50):
        if blob.is_file() and blob.stat().st_size:
            break
        time.sleep(0.1)
    else:
        raise RuntimeError(f"No W&B stream written to {folder}")
    return blob.relative_to(root).as_posix()


def sync_local(runs, output, project):
    os.environ.update(
        WANDB_MODE="offline",
        WANDB_SILENT="true",
        WANDB_DISABLE_GIT="true",
        WANDB_DISABLE_CODE="true",
        WANDB_CONSOLE="off",
    )
    ledger = output / "snapshots.json"
    done = read(ledger)
    count = 0
    for i, run in enumerate(runs, 1):
        key = snapshot_key(run, project)
        if key in done and (output / done[key]).is_file() and (output / done[key]).stat().st_size:
            continue
        done[key] = write_wandb(run, project, output, fingerprint(run, project))
        atomic(ledger, json.dumps(done, indent=2))
        count += 1
        if count % 10 == 0 or count == 1:
            print(f"W&B offline {i}/{len(runs)} · {run['study']} {run['method']}", flush=True)
    print(f"New W&B snapshots: {count}. Unchanged: {len(runs) - count}.", flush=True)


def csv_report(runs, output):
    tmp = output / "metrics.csv.tmp"
    fields = sorted(
        {k for run in runs for group in run["series"].values() for row in group for k in row if k != "x"}
    )
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["study", "method", "seed", "group", "axis", "x", *fields])
        for run in runs:
            for group, rows in run["series"].items():
                for row in rows:
                    writer.writerow(
                        [
                            run["study"],
                            run["method"],
                            run["seed"],
                            group,
                            run["axes"][group],
                            row["x"],
                            *(row.get(k, "") for k in fields),
                        ]
                    )
    tmp.replace(output / "metrics.csv")


def _identity(run):
    return run["study"], run["method"], run["seed"], run["source"]


def _previous_ids(old, path):
    # A newer snapshot of a running seed gets a new content ID. Keep its lineage
    # through HTML-only refreshes so old snapshots can be excluded from seed means.
    ids = set(old.get("previous_ids", ()))
    if old.get("wandb"):
        ids.add(Path(old["wandb"]).stem.removeprefix("run-"))
    if path:
        ids.discard(Path(path).stem.removeprefix("run-"))
    return sorted(ids)


def render(runs, output, project):
    from importlib.resources import files

    ledger = read(output / "snapshots.json")
    prior = {_identity(r): r for r in read(output / "index.json")}
    index = []
    for run in runs:
        path = ledger.get(snapshot_key(run, project))
        item = {
            **run,
            "labels": run_labels(run),
            "wandb": path if path and (output / path).is_file() else None,
        }
        if item["labels"]["task"] in (DARKPOINT, MULTIMODAL):
            item["previous_ids"] = _previous_ids(prior.get(_identity(run), {}), item["wandb"])
        index.append(item)
    atomic(
        output / "index.json",
        json.dumps(
            [{k: v for k, v in r.items() if k != "series"} for r in index], ensure_ascii=False, indent=2
        ),
    )
    group_report(index, output / "run_groups.csv")
    for task, name in ((DARKPOINT, "darkpoint"), (MULTIMODAL, "darkpoint_multimodal")):
        group_report([i for i in index if i["labels"]["task"] == task], output / f"{name}_groups.csv")
    template = files("icrl_bench.tracking").joinpath("dashboard.html").read_text(encoding="utf8")
    payload = json.dumps(index, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    atomic(
        output / "index.html",
        template.replace("__GENERATED__", datetime.now().astimezone().isoformat(timespec="seconds")).replace(
            "__DATA__", payload
        ),
    )


def group_report(index, dest):
    tmp = dest.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "study", "method", "seed", "seed_role", "group", "name", "tags", "wandb"])
        for item in index:
            labels = item["labels"]
            writer.writerow(
                [
                    labels["task"],
                    item["study"],
                    item["method"],
                    item["seed"],
                    labels["seed_role"],
                    labels["group"],
                    labels["name"],
                    " | ".join(labels["tags"]),
                    item["wandb"],
                ]
            )
    tmp.replace(dest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--extra-darkpoint", type=Path, action="append", default=[])
    cli.add_argument("--output", type=Path, default=Path("outputs/offline"))
    cli.add_argument("--project", default="icrl-bench")
    cli.add_argument(
        "--study", action="append", help="Exact study label. Use a separate output for a subset."
    )
    cli.add_argument("--html-only", action="store_true", help="Skip W&B. Write dashboard and CSV.")
    cli.add_argument(
        "--watch",
        type=int,
        metavar="SECONDS",
        help="Refresh HTML and CSV only, without creating snapshots each interval.",
    )
    args = cli.parse_args()
    if args.watch is not None and (args.watch < 10 or not args.html_only):
        cli.error("--watch requires --html-only and an interval of at least 10 seconds")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            runs = list(collect(args.runs))
            for root in args.extra_darkpoint:
                runs.extend(darkpoint_study(root))
            if args.study:
                runs = [r for r in runs if r["study"] in args.study]
            if not runs:
                cli.error("No matching experiment records")
            keys = {(r["study"], r["method"], r["seed"]) for r in runs}
            if len(keys) != len(runs):
                raise ValueError("Duplicate study, method and seed. Use separate output roots.")
            if not args.html_only:
                sync_local(runs, output, args.project)
            csv_report(runs, output)
            render(runs, output, args.project)
            print(f"{len(runs)} records: {output / 'index.html'}", flush=True)
            fcntl.flock(lock, fcntl.LOCK_UN)
            if not args.watch:
                break
            time.sleep(args.watch)


if __name__ == "__main__":
    main()
