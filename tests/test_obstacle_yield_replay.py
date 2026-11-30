"""Exercise the composed observation/monitor/policy path, without ROS."""
import json
import subprocess
import sys

from agilex_bringup.yield_replay import replay_scenarios


def states(records):
    return [r["decision"]["state"] for r in records]


def test_crossing_and_linger_stop_then_resume_same_requested_direction():
    rows = replay_scenarios()["scenarios"]["crossing_and_lingering"]
    assert states(rows) == ["BRAKING", "BRAKING", "HOLD", "HOLD", "CLEARING", "CLEARING", "CRUISE"]
    assert all(r["decision"]["stop_requested"] for r in rows[:-1])
    assert rows[-1]["decision"]["speed_limit_mps"] == .5


def test_silence_cannot_clear_and_fresh_recovery_requires_dwell():
    rows = replay_scenarios()["scenarios"]["sensor_dropout_and_recovery"]
    assert states(rows) == ["CRUISE", "BRAKING", "HOLD", "CLEARING", "CLEARING", "CRUISE"]
    assert rows[1]["assessment"]["issues"] == ("stale:external",)
    assert rows[1]["snapshot_revision"] == rows[0]["snapshot_revision"]


def test_detection_flicker_restarts_clearance_dwell():
    rows = replay_scenarios()["scenarios"]["clearance_flicker"]
    assert states(rows) == ["HOLD", "CLEARING", "HOLD", "CLEARING", "CLEARING", "CRUISE"]


def test_unobserved_disappearance_does_not_resume():
    rows = replay_scenarios()["scenarios"]["disappearance_outside_coverage"]
    assert states(rows) == ["HOLD"]*4
    assert "unresolved:external:person" in rows[-1]["assessment"]["issues"]


def test_cli_writes_finite_regenerable_report_with_inputs_and_source_hashes(tmp_path):
    output = tmp_path/"replay.json"
    subprocess.run([sys.executable, "-m", "agilex_bringup.yield_replay", "--output", str(output)], check=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema"] == "agilex_obstacle_yield_replay/v1"
    assert report["vehicle_profile"] is None
    assert len(report["source_sha256"]) == 4
    assert all(len(digest) == 64 for digest in report["source_sha256"].values())
    assert report["scenarios"]["crossing_and_lingering"][0]["observation"]["source"] == "external"
