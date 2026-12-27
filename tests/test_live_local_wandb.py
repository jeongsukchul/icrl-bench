import json
import sys
from types import SimpleNamespace

import live_local_wandb as monitor

from icrl_bench.tracking.live import describe, events, finished


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_stream_resume_local_only(tmp_path, monkeypatch):
    folder = tmp_path / "seed_42" / "point"
    dump(
        folder / "config.json",
        dict(
            task="darkpoint",
            seed=42,
            episodes=2,
            total_transitions=12,
            student_transitions=10,
            secret="do-not-log",
        ),
    )
    log = folder / "metrics.jsonl"
    log.write_text('{"stage":"training","total_interactions":3,"loss":1}\n{"stage"')
    spec = describe("darkpoint_strict", folder)
    assert "secret" not in json.dumps(spec)
    assert len(list(events(folder))) == 1 and not finished(folder)
    with log.open("a") as file:
        file.write(':"evaluation","step":4,"cohort":"ID","trial_return":1,"cost":2,"violation":0.5}\n')
    trial = dict(episode_return=[[1, 0], [1, 1]], episode_cost=[[1, 3], [5, 0]], initial_budget=[1, 3])
    dump(folder / "evaluation/004.json", dict(cohorts={s: dict(by_trial=trial) for s in ("ID", "OOD")}))
    dump(folder / "complete.json", {"completed": True})
    assert describe("darkpoint_strict", folder)["id"] == spec["id"]
    seen = []

    class Fake:
        step = 1
        offline = False
        url = "local"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def define_metric(self, *args, **kw):
            pass

        def log(self, row, step, commit):
            assert commit
            seen.append((step, row))

    def init(**opts):
        assert opts["settings"].base_url == "http://127.0.0.1:8080"
        assert opts["project"] == "icrl-bench" and opts["resume"] == "allow"
        return Fake()

    monkeypatch.setattr(monitor, "HOME", tmp_path)
    monkeypatch.setattr(monitor.os, "environ", {})
    monkeypatch.setitem(
        sys.modules, "wandb", SimpleNamespace(__version__="0.19", Settings=SimpleNamespace, init=init)
    )
    monitor.stream(folder, spec, ("test", "test"))
    assert [n for n, _ in seen] == [1, 2, 3]
    assert seen[0][1]["axis/eval_ID"] == 6
    assert seen[-1][1]["OOD/violation_prefix"] == 0.5
    assert seen[-1][1]["ID/any_violation"] == 1.0
    assert seen[-1][1]["ID/return_sum"] == 1.5
    assert seen[-1][1]["axis/episode"] == 2


def test_adapter_validation_and_identity(tmp_path):
    folder = tmp_path / "z16/models/fm"
    dump(folder / "config.json", dict(method="fm", seed=42))
    (folder / "metrics.jsonl").write_text('{"stage":"fit","updates":20,"loss":2,"validation":{"energy":3}}\n')
    one = describe("teacher_dims_1214", folder)
    assert one["config"]["latent_dim"] == 16
    assert one["job_type"] == "posterior-fit"
    assert list(events(folder))[0]["validation/energy"] == 3
    dump(folder / "config.json", dict(method="fm", seed=43))
    assert one["id"] != describe("teacher_dims_1214", folder)["id"]
