"""Local reports must not depend on a simulator, a GPU or a W&B login."""

import csv
import json
import sys

import pytest

from icrl_bench.tracking import offline
from icrl_bench.tracking.labels import run_labels
from icrl_bench.tracking.records import collect, darkpoint, episodes, record, training


def sample():
    run = record("trial", "fm", 42, "runs/trial", {"K": 2, "password": "ignored"})
    run["config"]["K"] = 2
    episodes(run, "ID", [[0, 1], [1, 1]], costs=[[1, 2], [2, 0]], budgets=[1, 1])
    episodes(run, "OOD", [[0, 0], [0, 1]], costs=[[2, 1], [1, 1]], budgets=[1, 1])
    return run


def test_history_steps_and_k_are_separate(tmp_path):
    run = sample()
    p = tmp_path / "metrics.jsonl"
    p.write_text('{"steps":1,"loss":1}\n{"steps":1,"loss":0.3,"validation":{"err":0.2}}\n{"steps":')
    training(run, p)
    events = list(offline.events(run))
    assert len(events) == 3
    assert events[0]["axis/episode"] == 1
    assert events[0]["ID/return"] == 0.5
    assert events[0]["OOD/return"] == 0
    assert events[1]["ID/violation_prefix"] == 0.5
    assert events[1]["ID/any_violation"] == 1
    assert events[2] == {"axis/steps": 1, "train/loss": 0.3, "train/val_err": 0.2}
    assert "password" not in run["config"]


def test_posthoc_darkpoint_protocol(tmp_path):
    folder = tmp_path / "seed42" / "point"
    ev = folder / "evaluation"
    ev.mkdir(parents=True)
    cfg = dict(task="darkpoint", seed=42, total_transitions=200, student_transitions=150)
    (folder / "config.json").write_text(json.dumps(cfg))
    data = dict(episode_return=[[0, 1]], episode_cost=[[2, 1]], initial_budget=[1])
    report = dict(
        eval_seed=11,
        episodes=2,
        horizon=75,
        history_retained=True,
        worlds_per_cohort=1,
        cohorts={"ID": {"by_trial": data}},
    )
    for step in (150, 50):
        (ev / f"{step}.json").write_text(json.dumps(dict(report, step=step)))
    (run,) = darkpoint(tmp_path)
    assert [p["x"] for p in run["series"]["eval_ID"]] == [100, 200]
    assert run["config"]["ID_checkpoint"] == 200
    assert set(run["series"]) == {"eval_ID", "ID"}
    (ev / "151.json").write_text(json.dumps(dict(report, eval_seed=12, step=151)))
    with pytest.raises(ValueError, match="protocol"):
        list(darkpoint(tmp_path))


def test_html_csv_without_wandb(tmp_path, monkeypatch):
    run = record("xland", "</script>", 44, "source", {})
    run["config"]["K"] = 2
    episodes(run, "ID", [[1, 0]])
    monkeypatch.setattr(sys, "argv", ["icrl-offline", "--html-only", "--output", str(tmp_path)])
    monkeypatch.setattr(offline, "collect", lambda root: [run])
    monkeypatch.setattr(offline, "sync_local", lambda *a: pytest.fail("unexpected SDK call"))
    offline.main()
    assert r"\u003c/script>" in (tmp_path / "index.html").read_text()
    assert json.loads((tmp_path / "index.json").read_text())[0]["wandb"] is None
    with (tmp_path / "metrics.csv").open() as f:
        first, last = list(csv.DictReader(f))
    assert "cost" not in first
    assert last["return_sum"] == "1.0"


def test_snapshots_are_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(offline.os, "environ", {})
    recorded = []

    def writer(run, project, output, uid):
        recorded.append(uid)
        assert offline.os.environ["WANDB_MODE"] == "offline"
        (output / uid).write_bytes(b"stream")
        return uid

    monkeypatch.setattr(offline, "write_wandb", writer)
    run = sample()
    for _ in range(2):
        offline.sync_local([run], tmp_path, "demo")
    run["config"]["nfe"] = 16
    offline.sync_local([run], tmp_path, "demo")
    assert len(set(recorded)) == len(recorded) == 2


def test_wandb_groups_only_vary_replicate_and_runtime():
    def labels(seed=42, study="darkpoint_strict", method="fm_sample", **overrides):
        cfg = dict(
            seed=seed,
            eval_seed=98,
            noise_seed=4,
            lr=0.001,
            envs=16,
            particles=16,
            treatment=dict(estimator="fm", readout="sample"),
        )
        cfg.update(overrides)
        return run_labels(record(study, method, seed, "runs", cfg))

    base = labels()
    assert base["group"] == labels(44, device="GPU")["group"]
    assert base["name"] != labels(44)["name"]
    assert "DarkPoint" in base["name"] and "task=DarkPoint" in base["tags"]
    assert "readout=sample" in base["tags"]
    for options in (
        dict(eval_seed=99),
        dict(noise_seed=5),
        dict(lr=0.005),
        dict(envs=32),
        dict(particles=32),
        dict(method="fm_mean"),
        dict(study="xland_joint"),
        dict(seed="aggregate"),
        dict(treatment=dict(estimator="fm", readout="mean")),
        dict(settings=dict(reward_factor=2)),
    ):
        assert base["group"] != labels(**options)["group"]
    assert labels(study="experiment_c · M1")["group"] != labels(study="experiment_c · M2")["group"]
    assert (
        labels(study="xland_posterior", train_steps=34)["group"]
        == labels(study="xland_posterior", train_steps=42)["group"]
    )


def test_existing_metadata_preserves_user_tags():
    from import_wandb_local import mark_previous, update_existing

    node = dict(id="stored", displayName="old", tags=["manual"], group="old", jobType="")
    labels = run_labels(sample())

    def api(query, **args):
        assert "summaryMetrics" not in query and "config" not in query
        node.update(displayName=args["display"], tags=args["tags"], group=args["group"], jobType=args["job"])
        return dict(upsertBucket=dict(bucket=node))

    assert update_existing(api, node, labels)
    assert "manual" in node["tags"]
    assert not update_existing(api, node, labels)
    node["tags"].extend(["task=DarkPoint", "suite=standard"])
    mm = run_labels(record("experiment_c · M4", "fm", 42, "file.csv", {}))
    assert update_existing(api, node, mm)
    assert {"task=DarkPoint-Multimodal", "suite=multimodal", "manual"} <= set(node["tags"])
    assert not {"task=DarkPoint", "suite=standard"} & set(node["tags"])
    assert mark_previous(api, node, mm)
    assert "snapshot=previous" in node["tags"] and "snapshot=current" not in node["tags"]
    assert node["group"] != mm["group"] and not mark_previous(api, node, mm)


def test_darkpoint_task_and_policy_tags():
    for treatment, expected in (
        (dict(estimator="gmm", readout="sample", explicit=True), "public+z"),
        (dict(estimator="fm", readout="set", explicit=True), "public+set"),
        (dict(estimator="fm", readout="tilt", temperature=0.4), "history+z"),
        (dict(estimator="none", readout="zero"), "history"),
    ):
        label = run_labels(record("darkpoint_mixture", "arm", 42, "p", {"treatment": treatment}))
        assert {"task=DarkPoint", "suite=standard", f"policy_input={expected}"} <= set(label["tags"])
    for suffix in ("M1", "M2", "M4"):
        mm = run_labels(record("darkpoint_decision · " + suffix, "fm", 45, "file", {}))
        assert mm["name"].startswith("DarkPoint-Multimodal · ")
        assert {"suite=multimodal", "seed_role=estimator", f"modes={suffix[1:]}"} <= set(mm["tags"])


def test_multimodal_discovery_and_pairing(tmp_path):
    header = "split,method,estimator_seed,eval_seed,modes,geometry,tasks,K,H,retain_history,k,return\n"
    row = "ID,fm,45,11,2,all,32,1,75,True,1,0.5\n"
    path = tmp_path / "new_control"
    path.mkdir()
    cfg = dict(train_range=[0, 1], ood_range=[1, 2], hazards=[], seeds=[45])
    (path / "config.json").write_text(json.dumps(dict(cfg=cfg)))
    (path / "curves.csv").write_text(header + row)
    rejected = tmp_path / "darkpoint_decision"
    rejected.mkdir()
    (rejected / "curves.csv").write_text(header + row)
    (run,) = collect(tmp_path)
    assert run["source"] == str(path / "curves.csv")
    assert run_labels(run)["task"] == "DarkPoint-Multimodal"
    assert "seeds" not in run["protocol"]["controlled"]
    (path / "curves.csv").write_text(header + row + row.replace("ID", "OOD").replace(",11,", ",12,"))
    with pytest.raises(ValueError, match="protocol"):
        list(collect(tmp_path))


def test_current_and_superseded_runs(tmp_path):
    from import_wandb_local import indexed_runs

    run = sample()
    run["study"] = "darkpoint_new"
    ledger = {}
    for old in ("a" * 20, "b" * 20):
        blob = tmp_path / "wandb" / old / f"run-{old}.wandb"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b"test")
        ledger[offline.snapshot_key(run, "test")] = str(blob.relative_to(tmp_path))
        (tmp_path / "snapshots.json").write_text(json.dumps(ledger))
        offline.render([run], tmp_path, "test")
        if old.startswith("a"):
            run["config"]["ID_checkpoint"] = 10
            offline.render([run], tmp_path, "test")  # HTML-only refresh has no new stream yet
    current, previous = indexed_runs(tmp_path)
    assert list(current) == ["b" * 20] and previous == {"a" * 20: "b" * 20}
    assert len((tmp_path / "darkpoint_groups.csv").read_text().splitlines()) == 2
    assert len((tmp_path / "darkpoint_multimodal_groups.csv").read_text().splitlines()) == 1


def test_racing_seed_and_track():
    from icrl_bench.tracking.labels import racing_settings

    def options(track, seed):
        return racing_settings(
            dict(seed=seed, environment=dict(map=track), wandb=dict(tags=["pilot"])), seed, 100
        )

    assert options("AUT", 42)["group"] == options("AUT", 43)["group"]
    assert options("AUT", 42)["group"] != options("GBR", 42)["group"]
    assert {"pilot", "task=F1TENTH", "map=GBR", "seed=42"} <= set(options("GBR", 42)["tags"])
