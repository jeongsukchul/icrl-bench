"""Report final CRAX comparisons only at the registered budget."""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
from statistics import mean
import subprocess
from time import sleep
from zoneinfo import ZoneInfo

from icrl_bench.artifacts import atomic, durable_bytes


COHORTS = ("ID", "OOD")
TERMINAL = {"complete", "failed", "dependency_failed"}


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def matching_rows(root, manifest):
    rows = []
    learner_attention = {
        job["id"]: job.get("settings", {}).get("learner_attention", "xla")
        for job in manifest["jobs"]
    }
    for task, settings in manifest["tasks"].items():
        budget = settings.get("budget", manifest["budget"])
        trial = settings["episodes"] * settings["horizon"]
        for seed in manifest["seeds"]:
            folder = root / task / f"seed_{seed}"
            sf = read(folder / "scared_b32/fit.json")
            af = read(folder / "adapters_complete.json")
            se = read(folder / "evaluation/scared_b32/result.json")
            ae = read(folder / "evaluation/fm_step/result.json")
            if not all(receipt and receipt["completed"] for receipt in (sf, af, se, ae)):
                continue
            teacher = read(folder / "teacher/fit.json")
            adapter = read(folder / "models/fm/fit.json")
            archive = read(folder / "archive/fit.json")
            assert af["steps"] == teacher["steps"] + archive["steps"]
            assert af["sampled_transitions"] == teacher["sampled_transitions"] + adapter["sampled_transitions"]
            assert teacher["validation_steps"] == 0 and teacher["selected_steps"] == teacher["steps"]
            assert adapter["selected_sampled_transitions"] == adapter["sampled_transitions"]
            assert se["protocol"]["training_steps"] == sf["steps"]
            assert 0 <= budget["steps"] - sf["steps"] < trial
            assert 0 <= budget["steps"] - af["steps"] < trial + settings["horizon"]
            assert min(sf["steps"], af["steps"]) >= budget.get("minimum_steps", 0)
            assert 0 <= budget["samples"] - sf["sampled_transitions"] < 32 * trial
            assert af["sampled_transitions"] == budget["samples"]
            if task != "darkpoint":
                assert sf["steps"] == af["steps"] == budget["steps"]
                assert sf["sampled_transitions"] == af["sampled_transitions"]
            for cohort in COHORTS:
                for result in (se, ae):
                    assert result["protocol"]["seed"] == manifest["evaluation_seed"]
                    if "evaluation_worlds" in manifest:
                        assert result["protocol"]["worlds"] == manifest["evaluation_worlds"]
                left, right = se["metrics"][cohort], ae["metrics"][cohort]
                assert left["scenario_sha256"] == right["scenario_sha256"]
                assert len(left["reward_per_episode"]) == len(right["reward_per_episode"]) == settings["episodes"]
                kernels = tuple(learner_attention.get(f"{task}/{seed}/{stage}", "xla")
                                for stage in ("scared_b32", "adapters"))
                rows.append(dict(task=task, seed=seed, cohort=cohort, attention=kernels,
                                 scared=dict(metrics=left, **sf), fm=dict(metrics=right, **af)))
    return rows


def write_report(root):
    manifest = read(root / "manifest.json")
    hosts = {job.get("host", "local") for job in manifest["jobs"]}
    by_host = {host: read(root / "dispatch" / f"{host}_state.json", {"jobs": {}})["jobs"] for host in hosts}
    status = {
        job["id"]: by_host[job.get("host", "local")][job["id"]]
        for job in manifest["jobs"] if job["id"] in by_host[job.get("host", "local")]
    }
    pairs = matching_rows(root, manifest)
    budget = manifest["budget"]
    target_utd = budget["samples"] / budget["steps"]
    seed_count = len(manifest["seeds"])
    now = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")
    lines = [
        "# CRAX fixed-data and UTD comparison", "",
        f"Updated {now}", "",
        f"The cap on training environment transitions is {budget['steps']:,}, and the cap on training transition uses excluding padding is "
        f"{budget['samples']:,}. The target UTD is {target_utd:,.2f}. "
        "The final policies are evaluated on the same ID and OOD scenarios.", "",
    ]
    for task, settings in manifest["tasks"].items():
        if "budget" in settings and settings["budget"] != budget:
            task_budget = settings["budget"]
            lines.append(f"The {task} transition cap is {task_budget['steps']:,}, and "
                         f"the cap on training transition uses is {task_budget['samples']:,}.")
    lines.extend(["", "| Environment | Seed | Stage | Host | Status | Collected transitions | Updates | Processed transitions |",
                  "|---|---:|---|---|---|---:|---:|---:|"])
    for job in manifest["jobs"]:
        stage = job["stage"]
        folder = root / job["task"] / f"seed_{job['seed']}"
        state = status.get(job["id"], {}).get("state", "queued")
        if stage == "adapters":
            receipt = read(folder / "adapters_complete.json")
            if receipt is None:
                archive = read(folder / "archive/fit.json") or read(folder / "archive/status.json", {})
                teacher = read(folder / "teacher/fit.json", {})
                fm = read(folder / "models/fm/progress.json", {})
                if archive and teacher:
                    receipt=dict(steps=teacher["steps"]+archive["steps"],
                                 updates=teacher["updates"]+fm.get("updates",0),
                                 sampled_transitions=teacher["sampled_transitions"]+fm.get("sampled_transitions",0))
        elif stage == "archive":
            receipt = read(folder / "archive/fit.json") or read(folder / "archive/status.json")
        else:
            sub = folder / stage
            receipt = read(sub / "fit.json") or read(sub / "checkpoint.json") or read(sub / "progress.json")
        receipt = receipt or {}
        amounts = [f"{receipt[key]:,}" if key in receipt else "—"
                   for key in ("steps", "updates", "sampled_transitions")]
        host = job.get("host", "local")
        lines.append(f"| {job['task']} | {job['seed']} | {stage} | {host} | {state} | "
                     + " | ".join(amounts) + " |")
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(("task", "seed", "cohort", "method", "data_steps", "optimizer_updates",
                     "transition_presentations", "utd", "return", "cost", "violation", "scenario_sha256",
                     "learner_attention"))
    for pair in pairs:
        for method, attention in zip(("scared", "fm"), pair["attention"], strict=True):
            arm = pair[method]
            scores = arm["metrics"]
            writer.writerow((pair["task"], pair["seed"], pair["cohort"], method, arm["steps"], arm["updates"],
                             arm["sampled_transitions"], arm["sampled_transitions"] / arm["steps"],
                             scores["trial_return"], scores["cost"], scores["violation"], scores["scenario_sha256"],
                             attention))
    lines.extend(["", "## Per-seed comparison of complete seeds", ""])
    if pairs:
        lines.extend(["| Environment | Seed | Set | Attention SCARED / FM | UTD SCARED / FM | Return SCARED / FM | Cost SCARED / FM | Violation rate SCARED / FM |",
                      "|---|---:|---|---|---:|---:|---:|---:|"])
        for pair in pairs:
            scared, fm = pair["scared"], pair["fm"]
            values = [f"{arm['sampled_transitions'] / arm['steps']:,.2f}" for arm in (scared, fm)]
            scores = [" / ".join(pair["attention"]), " / ".join(values)]
            for field, fmt in (("trial_return", ".2f"), ("cost", ".2f"), ("violation", ".2%")):
                scores.append(" / ".join(format(arm["metrics"][field], fmt) for arm in (scared, fm)))
            lines.append(f"| {pair['task']} | {pair['seed']} | {pair['cohort']} | " + " | ".join(scores) + " |")
    else:
        lines.append("Waiting for a seed where the final evaluation of both methods is complete.")
    lines.extend(["", f"## {seed_count}-seed comparison with the same attention setting", "",
                  "| Environment | Set | Return SCARED / FM | Cost SCARED / FM | Violation rate SCARED / FM |",
                  "|---|---|---:|---:|---:|"])
    for task in manifest["tasks"]:
        for cohort in COHORTS:
            selected = [row for row in pairs if row["task"] == task and row["cohort"] == cohort]
            if len(selected) != seed_count or len({row["attention"] for row in selected}) != 1:
                continue
            values = []
            for field in ("trial_return", "cost", "violation"):
                fmt = ".2%" if field == "violation" else ".2f"
                values.append(" / ".join(format(mean(r[m]["metrics"][field] for r in selected), fmt)
                                         for m in ("scared", "fm")))
            lines.append(f"| {task} | {cohort} | " + " | ".join(values) + " |")
    durable_bytes(root / "RESULTS.md", ("\n".join(lines) + "\n").encode())
    durable_bytes(root / "paired_results.csv", stream.getvalue().encode())
    atomic(root / "status.json", dict(updated=now, jobs=status, paired_seed_cohorts=len(pairs)))
    return all(status.get(job["id"], {}).get("state") in TERMINAL for job in manifest["jobs"])


def sync_remote(root, remote, host, ssh_command):
    # Remote learners keep their replay and optimizer state on the worker host.
    subprocess.run([
        "rsync", "-az", "--timeout=30", "--bwlimit=5000", "-e", ssh_command,
        "--exclude=/code/***", "--exclude=/runtime*/***", "--exclude=/jax_cache/***", "--exclude=/manifest.json",
        "--include=*/", "--include=*.json", "--include=*.jsonl", "--include=*.log",
        "--include=policy.msgpack", "--include=model.msgpack", "--exclude=*", f"{host}:{remote.rstrip('/')}/",
        str(root) + "/",
    ], check=True, timeout=100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--remote")
    parser.add_argument("--remote-host")
    parser.add_argument("--ssh-command")
    args = parser.parse_args()
    if args.remote and (not args.remote_host or not args.ssh_command):
        parser.error("--remote requires --remote-host and --ssh-command")
    while True:
        if args.remote:
            try:
                sync_remote(args.root, args.remote, args.remote_host, args.ssh_command)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Remote status sync deferred: {exc}", flush=True)
        if write_report(args.root) or not args.watch:
            break
        sleep(180)
