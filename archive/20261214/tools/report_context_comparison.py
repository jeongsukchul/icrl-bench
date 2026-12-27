"""Read-only result watcher; writes a terminal report after the bounded study ends.

Training code, checkpoints and queue ownership are not modified. Missing or
failed jobs remain explicit and cannot be reported as a complete comparison.
"""

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def write(path, text):
    pending = path.with_name(path.name + ".pending")
    pending.write_text(text)
    pending.replace(path)


def generate(root):
    queue = read(root / "reports/queue.json")
    protocol = read(root / "reports/protocol.json")
    states = Counter(j["status"] for j in queue["jobs"])
    rows = []
    for job in queue["jobs"]:
        for cohort in ["ID", "OOD"]:
            for method in protocol["methods"]:
                path = root / "runs" / job["name"] / (cohort + "_" + method) / "result.json"
                if path.exists():
                    r = read(path)
                    assert r["completed"] and r["cohort"] == cohort and r["method"] == method
                    assert (
                        r["latent_dimension"] == 8
                        and r["physical_context_dimension"] == job["context_dimension"]
                    )
                    assert not r["generated_latent_encoded_again"] and not r["selector_receives_true_context"]
                    assert not r["bank_used"] and r["extra_critic_networks"] == 0
                    rows.append(dict(r, family=job["family"], result_path=str(path)))
    expected = len(queue["jobs"]) * 2 * len(protocol["methods"])
    finished = all(j["status"] in {"complete", "failed"} for j in queue["jobs"])
    complete = states["complete"] == len(queue["jobs"]) and len(rows) == expected
    lines = [
        "Physical c8/c16 -> latent z8: direct-z FM comparison",
        time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "COMPLETE"
        if complete
        else "ENDED WITH MISSING/FAILED RUNS"
        if finished
        else "IN PROGRESS; provisional results",
        f"Jobs: {dict(states)}; evaluations: {len(rows)}/{expected}",
        "FM target: stored z8=E_frozen(actual c); samples are NOT encoded again.",
        "Both arms use the same frozen Cost20 proposal per family and matched additional training.",
        "FM uses Uniform-ID collection. No OOD training or additional Q/ensemble.",
        "Historical theta-space FM is a different algorithm and is excluded from this table.",
    ]
    for cohort in ["ID", "OOD"]:
        lines.extend(
            [
                "",
                cohort + " ONLY",
                "AGGREGATE: collision events/worlds, percentage, mean Return, seed variability",
            ]
        )
        for cdim in [8, 16]:
            for method in protocol["methods"]:
                rr = sorted(
                    (
                        r
                        for r in rows
                        if r["cohort"] == cohort
                        and r["physical_context_dimension"] == cdim
                        and r["method"] == method
                    ),
                    key=lambda r: r["family"],
                )
                if not rr:
                    continue
                events, worlds = sum(r["collision_events"] for r in rr), sum(r["worlds"] for r in rr)
                ret = sum(r["mean_Return"] * r["worlds"] for r in rr) / worlds
                spread = statistics.stdev(r["collision_percent"] for r in rr) if len(rr) > 1 else None
                sd = f"{spread:.2f}pp" if spread is not None else "n/a(one seed)"
                lines.append(
                    f" c{cdim:2} {method:10}: {events:3}/{worlds:<3} ({100 * events / worlds:6.2f}%), Return={ret:8.2f}, collision seed SD={sd}, seeds={[r['family'] for r in rr]}"
                )
        lines.append("PER SEED")
        for family in protocol["families"]:
            for cdim in [8, 16]:
                for method in protocol["methods"]:
                    r = next(
                        (
                            r
                            for r in rows
                            if (r["family"], r["physical_context_dimension"], r["cohort"], r["method"])
                            == (family, cdim, cohort, method)
                        ),
                        None,
                    )
                    if r:
                        lines.append(
                            f" seed{family} c{cdim:2} {method:10}: {r['collision_events']:3}/{r['worlds']}, collision={r['collision_percent']:6.2f}%, Return={r['mean_Return']:8.2f}"
                        )
        lines.append(
            "MATCHED CHANGES: positive collision delta means WORSE; positive Return delta means BETTER"
        )
        for cdim in [8, 16]:
            for method in protocol["methods"]:
                if method == "nominal":
                    continue
                pairs = []
                for family in protocol["families"]:
                    r = next(
                        (
                            r
                            for r in rows
                            if (r["family"], r["physical_context_dimension"], r["cohort"], r["method"])
                            == (family, cdim, cohort, method)
                        ),
                        None,
                    )
                    base = next(
                        (
                            r
                            for r in rows
                            if (r["family"], r["physical_context_dimension"], r["cohort"], r["method"])
                            == (family, cdim, cohort, "nominal")
                        ),
                        None,
                    )
                    if r and base:
                        assert r["physical_draws_identity"] == base["physical_draws_identity"]
                        pairs.append(
                            (
                                family,
                                r["collision_percent"] - base["collision_percent"],
                                r["mean_Return"] - base["mean_Return"],
                            )
                        )
                if pairs:
                    lines.append(
                        f" c{cdim} {method} - nominal: collision {statistics.mean(p[1] for p in pairs):+.2f}pp, Return {statistics.mean(p[2] for p in pairs):+.2f}; collision improves in {sum(p[1] < 0 for p in pairs)}/{len(pairs)} seeds"
                    )
        for method in protocol["methods"]:
            pairs = []
            for family in protocol["families"]:
                a = next(
                    (
                        r
                        for r in rows
                        if (r["family"], r["physical_context_dimension"], r["cohort"], r["method"])
                        == (family, 16, cohort, method)
                    ),
                    None,
                )
                b = next(
                    (
                        r
                        for r in rows
                        if (r["family"], r["physical_context_dimension"], r["cohort"], r["method"])
                        == (family, 8, cohort, method)
                    ),
                    None,
                )
                if a and b:
                    assert a["physical_draws_identity"] == b["physical_draws_identity"]
                    pairs.append(
                        (a["collision_percent"] - b["collision_percent"], a["mean_Return"] - b["mean_Return"])
                    )
            if pairs:
                lines.append(
                    f" c16 - c8 ({method}): collision {statistics.mean(p[0] for p in pairs):+.2f}pp, Return {statistics.mean(p[1] for p in pairs):+.2f}; matched seeds={len(pairs)}"
                )
    lines.extend(["", "FM TRAINING DIAGNOSTICS: fixed held-out FM loss, not a driving-performance metric"])
    for job in queue["jobs"]:
        path = root / "runs" / job["name"] / "fm/result.json"
        if path.exists():
            r = read(path)
            assert (
                r["target_dimension"] == 8
                and not r["encoder_updated"]
                and not r["post_sampling_encoder_used"]
            )
            lines.append(
                f" {job['name']}: validation FM MSE {r['initial_validation_MSE']:.6g} -> {r['validation_MSE']:.6g}; selected update={r['selected_update']}/{r['updates']}; frozen encoder SHA={r['encoder_sha256']}"
            )
    lines.extend(
        [
            "",
            "Only3 trained model families are planned; seed stability and stochastic evaluation uncertainty remain limited.",
            "Targets lie in E(c)'s image; box projection of generated z does not prove encoder-image membership.",
            "Do not interpret discounted collision Q predictions as calibrated collision probabilities.",
        ]
    )
    for job in queue["jobs"]:
        if job["status"] == "failed":
            lines.append(f"FAILED: {job['name']}; inspect logs/{job['name']}_attempt*.log")
    text = "\n".join(lines) + "\n"
    write(root / "reports/result_report.txt", text)
    write(
        root / "reports/report_status.json",
        json.dumps(
            dict(
                complete=complete,
                finished=finished,
                evaluations=len(rows),
                expected=expected,
                recorded=time.time(),
                reporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n",
    )
    return finished, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        done, text = generate(args.study.resolve())
        if done or not args.watch:
            print(text, flush=True)
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
