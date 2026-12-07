"""Saved profile edits are advisory while a session uses its frozen snapshot."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/bringup/agilex_bringup"))
from agilex_bringup.profile_changes import ProfileChanges
from agilex_bringup.session import Session, SessionConfig
from agilex_bringup.vehicle_profiles import load_profile, new_profile, save_profile


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setenv("AGILEX_STACK_ROOT", str(tmp_path))
    profile = new_profile()
    profile["limits"].update(forward_speed=.8, reverse_speed=.4)
    return save_profile(profile), profile


def test_only_semantic_profile_edits_need_restart(saved):
    path, profile = saved
    changes = ProfileChanges()
    changes.start(path, profile)
    assert changes.status() == (False, "")
    Path(path).write_text(json.dumps(profile, sort_keys=True, separators=(",", ":")))
    assert changes.status() == (False, "")
    profile["geometry"]["width"] = 1.2
    save_profile(profile, path)
    changed, message = changes.status()
    assert changed and "Stop and Start" in message
    profile["geometry"]["width"] = .74
    save_profile(profile, path)
    assert changes.status() == (False, "")


@pytest.mark.parametrize("edit", ["missing", "malformed", "invalid"])
def test_bad_saved_edits_are_reported_and_recovery_clears_notice(saved, edit):
    path, profile = saved
    changes = ProfileChanges()
    changes.start(path, profile)
    if edit == "missing":
        Path(path).unlink()
    elif edit == "malformed":
        Path(path).write_text("{incomplete")
    else:
        invalid = json.loads(json.dumps(profile))
        invalid["geometry"]["width"] = -1
        Path(path).write_text(json.dumps(invalid))
    changed, message = changes.status()
    assert changed and ("missing" if edit == "missing" else "attention") in message
    assert changes.original == profile
    save_profile(profile, path)
    assert changes.status() == (False, "")


def fake_processes(session, monkeypatch):
    monkeypatch.setattr(session, "_preflight", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(session, "_launch", lambda component, **_kwargs:
                        session.processes.update({component: SimpleNamespace(poll=lambda: None)}))
    monkeypatch.setattr(session, "_stop_component", lambda component: session.processes.pop(component, None))


def test_runtime_speed_delay_and_restart_use_the_right_profile_revision(saved, tmp_path, monkeypatch):
    path, source = saved
    session = Session(tmp_path)
    fake_processes(session, monkeypatch)
    session.start(SessionConfig(vehicle_profile=path, max_speed_mps=.3, steer_delay_s=.2))
    assert load_profile(session.profile_snapshot)["limits"]["forward_speed"] == .3
    assert session.profile_changes.status() == (False, "")
    session.set_max_speed(.15)
    session.config = session.config.updated(steer_delay_s=.4)
    assert session.profile_changes.status() == (False, "")
    source["geometry"]["width"] = 1.2
    save_profile(source, path)
    assert session.profile_changes.status()[0]
    assert load_profile(session.profile_snapshot)["geometry"]["width"] == .74
    session.stop()
    session.start(session.config)
    assert session.profile_changes.status() == (False, "")
    assert load_profile(session.profile_snapshot)["geometry"]["width"] == 1.2
    session.stop()


def test_supervisor_publishes_edit_notice_without_changing_motion(saved, tmp_path, monkeypatch):
    import rclpy
    from agilex_bringup.session_node import SessionManager

    path, profile = saved
    session = Session(tmp_path)
    fake_processes(session, monkeypatch)
    rclpy.init(args=[])
    manager = SessionManager(tmp_path, session)
    try:
        manager.config = SessionConfig(vehicle_profile=path)
        session.start(manager.config)
        session.run()
        before = dict(session.processes)
        profile["geometry"]["width"] = 1.2
        save_profile(profile, path)
        manager.publish_status(force=True)
        assert manager._last_status.profile_changed
        assert "Stop and Start" in manager._last_status.profile_change_message
        assert session.motion and session.processes == before
        assert load_profile(session.profile_snapshot)["geometry"]["width"] == .74
        session.stop()
        manager.publish_status(force=True)
        assert not manager._last_status.profile_changed
        assert not manager._last_status.profile_change_message
        session.start(manager.config)
        manager.publish_status(force=True)
        assert not manager._last_status.profile_changed
        assert load_profile(session.profile_snapshot)["geometry"]["width"] == 1.2
    finally:
        session.stop()
        manager.destroy_node()
        rclpy.shutdown()
