import stat

import import_wandb_local as wb
import pytest


def test_one_verified_login_and_noninteractive_reuse(tmp_path, monkeypatch):
    path = tmp_path / "keys/local-wandb.key"
    monkeypatch.setattr(wb, "KEY", path)
    monkeypatch.setattr(wb.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(wb.getpass, "getpass", lambda _: "test-only")
    monkeypatch.setattr(wb, "local_api", lambda key: lambda q: {"viewer": {"entity": "test"}})
    assert wb.local_login() == ("test-only", "test")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    monkeypatch.setattr(wb.getpass, "getpass", lambda _: pytest.fail("unexpected prompt"))
    assert wb.local_login(interactive=False) == ("test-only", "test")
    path.chmod(0o644)
    with pytest.raises(SystemExit, match="private"):
        wb.local_login()


def test_failed_key_rotation_preserves_previous_key(tmp_path, monkeypatch):
    path = tmp_path / "local-wandb.key"
    monkeypatch.setattr(wb, "KEY", path)
    monkeypatch.setattr(wb.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(wb.getpass, "getpass", lambda _: "rejected")
    monkeypatch.setattr(wb, "local_api", lambda key: lambda q: {"viewer": None})
    with pytest.raises(SystemExit, match="login failed"):
        wb.local_login()
    assert not path.exists()
    path.write_text("prior")
    path.chmod(0o600)
    with pytest.raises(SystemExit, match="login failed"):
        wb.local_login(replace=True)
    assert path.read_text() == "prior"


def test_supplement_does_not_duplicate_live_runs():
    tags = {"source=live", "study=darkpoint_strict", "seed=42", "method=fm_sample"}
    labels = dict(task="DarkPoint", tags=["study=darkpoint_strict", "seed=42", "method=fm_sample"])
    assert wb.live_match(labels, [tags])
    assert not wb.live_match(labels, [tags - {"seed=42"}])
    assert not wb.live_match(dict(labels, task="DarkPoint-Multimodal"), [tags])
