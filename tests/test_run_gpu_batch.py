"""Exercise GPU scheduling without touching any physical GPUs."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import run_gpu_batch as scheduler

UUID = "GPU-00000000-0000-0000-0000-000000000000"


def jobs(n):
    return [dict(name=f"job{i}", args=["task.py", str(i)], result=f"{i}.json") for i in range(n)]


def init(tmp_path, monkeypatch, n, extra=()):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", UUID)
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/should/not/use")
    monkeypatch.setattr(
        sys, "argv", ["run_gpu_batch.py", "jobs.json", "--status", "logs/status.json", *extra]
    )
    monkeypatch.setattr(
        scheduler,
        "query",
        lambda uuid, field, *args: {
            "uuid": UUID,
            "name": "NVIDIA B200",
            "pid": "",
            "memory.used": "0",
            "utilization.gpu": "0",
        }[field],
    )
    monkeypatch.setattr(scheduler.time, "sleep", lambda t: None)
    Path("jobs.json").write_text(json.dumps(jobs(n)))


def test_skip_and_unique(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("0.json").write_text('{"completed":true}')
    assert scheduler.pending(jobs(2)) == jobs(2)[1:]
    duplicate = jobs(2)
    duplicate[1]["result"] = "./0.json"
    with pytest.raises(ValueError):
        scheduler.pending(duplicate)


@pytest.mark.parametrize("count,expected", [(1, [1]), (2, [2]), (3, [3]), (4, [4]), (5, [4, 1])])
def test_launch(tmp_path, monkeypatch, count, expected):
    init(tmp_path, monkeypatch, count)
    sizes = []

    def capture(group, env, logs, save):
        sizes.append(len(group))
        assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
        if len(group) > 1:
            assert env["CUDA_MPS_PIPE_DIRECTORY"].startswith("/tmp/icrl-mps-")
            assert Path(env["CUDA_MPS_PIPE_DIRECTORY"]).is_dir()
        else:
            assert "CUDA_MPS_PIPE_DIRECTORY" not in env
        return []

    monkeypatch.setattr(scheduler, "run_group", capture)
    with patch.object(scheduler.subprocess, "run") as start, patch.object(scheduler, "control") as stop:
        scheduler.main()
    assert sizes == expected
    assert start.call_count == stop.call_count == int(count > 1)
    if count > 1:
        assert stop.call_args.args[1] == "quit"
        assert not Path(stop.call_args.args[0]["CUDA_MPS_PIPE_DIRECTORY"]).exists()
    assert os.environ["CUDA_MPS_PIPE_DIRECTORY"] == "/should/not/use"


def test_guard_and_occupancy(tmp_path, monkeypatch):
    init(tmp_path, monkeypatch, 2, ["--before", "occupied"])
    with patch.object(scheduler, "run_group") as launch:
        Path("occupied").touch()
        scheduler.main()
        Path("occupied").unlink()
        monkeypatch.setattr(
            scheduler,
            "query",
            lambda uuid, field, *args: {"uuid": UUID, "name": "NVIDIA B200", "pid": "99"}[field],
        )
        with pytest.raises(RuntimeError, match="occupied"):
            scheduler.main()
        launch.assert_not_called()


def test_mps_clients_and_one_failed_job(tmp_path, monkeypatch):
    init(tmp_path, monkeypatch, 2)
    Path("0.json").write_text('{"completed":true}')
    statuses = {}

    def save(name, state, **fields):
        statuses[name] = state

    with (
        patch.object(scheduler.subprocess, "Popen") as spawn,
        patch.object(scheduler, "control", side_effect=[["90"], ["1", "2"]]),
    ):
        from unittest.mock import Mock

        spawn.side_effect = [Mock(pid=1, returncode=0), Mock(pid=2, returncode=1)]
        failed = scheduler.run_group(jobs(2), {}, tmp_path, save)
    assert failed == ["job1"]
    assert statuses == {"job0": "done", "job1": "failed"}


def test_daemon_closed_on_failure(tmp_path, monkeypatch):
    init(tmp_path, monkeypatch, 2)
    with patch.object(scheduler.subprocess, "run"), patch.object(scheduler, "control") as stop:
        with pytest.raises(ValueError):
            with scheduler.environment(UUID, True):
                raise ValueError
        assert stop.call_args.args[1] == "quit"


def test_4500_uses_pair_lock_and_checks_hold(tmp_path, monkeypatch, capsys):
    init(tmp_path, monkeypatch, 3, ["--blackwell-root", str(tmp_path), "--plan"])
    scheduler.main()
    assert capsys.readouterr().out.splitlines() == ["MPS job0 job1", "solo job2"]
    monkeypatch.setattr(
        scheduler, "query", lambda uuid, field: {"index": "3", "name": "NVIDIA RTX PRO 4500 Blackwell"}[field]
    )
    lock = tmp_path / "gpu-3.lock"
    lock.touch()
    assert scheduler.device_lock(UUID, tmp_path) == lock
    holds = tmp_path / "resource_controls/gpu_holds.json"
    holds.parent.mkdir()
    holds.write_text(json.dumps({"holds": [{"device_name_contains": "4500", "hold_until_unix": 2**34}]}))
    with pytest.raises(RuntimeError, match="hold"):
        scheduler.check_hold(tmp_path)
    holds.write_text(json.dumps({"holds": [{"device_name_contains": "4500", "hold_until_unix": 0}]}))
    scheduler.check_hold(tmp_path)
