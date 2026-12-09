"""Exercise shared ROS output across real Git branch switches and failed builds."""

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts/build_state.py"


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def workspace(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "-c", "user.name=Test", "-c", "user.email=test@example.com",
        "commit", "-q", "--allow-empty", "-m", "Initial")
    return tmp_path


def state(root, action, *, success=True, distro="lyrical"):
    result = subprocess.run([sys.executable, str(HELPER), action, str(root), distro],
                            capture_output=True, text=True)
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result


def touch(root, relative):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("keep\n")
    return path


@pytest.mark.parametrize("first,second", [("main", "diff_drive_addition"),
                                         ("diff_drive_addition", "main")])
def test_switch_rejects_old_overlay_and_resets_only_generated_output(workspace, first, second):
    git(workspace, "branch", "-m", first)
    state(workspace, "prepare")
    old_message = touch(workspace, "install/lyrical/agilex_msgs/msg/__init__.py")
    old_config = workspace / "build/lyrical/localization/config/slam_toolbox.yaml"
    old_config.parent.mkdir(parents=True)
    old_config.symlink_to(workspace / "src/deleted.yaml")
    preserved = [touch(workspace, name) for name in (
        "src/localization/config.yaml", "maps/test.pcd", "rosbags/test.db3", "log/session.log",
        "build/jazzy/object.o", "install/jazzy/setup.bash",
    )]
    state(workspace, "finish")
    state(workspace, "check")
    git(workspace, "switch", "-q", "-c", second)
    assert "scripts/build.sh all" in state(workspace, "check", success=False).stderr
    state(workspace, "prepare")
    assert not old_message.exists()
    assert not old_config.is_symlink()
    assert all(path.read_text() == "keep\n" for path in preserved)
    state(workspace, "check", success=False)
    state(workspace, "finish")
    state(workspace, "check")


def test_incremental_build_prunes_deleted_data_without_losing_build_cache(workspace):
    state(workspace, "prepare")
    cached = touch(workspace, "build/lyrical/package/object.o")
    for name in ("build", "install"):
        link = workspace / name / "lyrical/config/removed.yaml"
        link.parent.mkdir(parents=True)
        link.symlink_to(workspace / "src/removed.yaml")
    state(workspace, "finish")
    state(workspace, "prepare")
    assert cached.exists()
    assert not list(workspace.glob("*/lyrical/config/removed.yaml"))
    state(workspace, "check", success=False)
    # A failed/interrupted build can resume without discarding completed work.
    state(workspace, "prepare")
    assert cached.exists()
    state(workspace, "finish")
    state(workspace, "check")


def test_legacy_and_corrupt_state_require_a_clean_build(workspace):
    for content in (None, "broken json", "[]"):
        artifact = touch(workspace, "install/lyrical/old-package")
        marker = workspace / "build/lyrical/.agilex-build-state.json"
        if content is None:
            marker.unlink(missing_ok=True)
        else:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(content)
        state(workspace, "check", success=False)
        state(workspace, "prepare")
        assert not artifact.exists()


def test_switch_during_build_cannot_mark_output_ready(workspace):
    state(workspace, "prepare")
    git(workspace, "switch", "-q", "-c", "other")
    state(workspace, "finish", success=False)
    state(workspace, "check", success=False)


def test_detached_checkout_and_source_archive(workspace):
    git(workspace, "checkout", "-q", "--detach")
    state(workspace, "prepare")
    state(workspace, "finish")
    state(workspace, "check")
    shutil.rmtree(workspace / ".git")
    state(workspace, "check", success=False)
    state(workspace, "prepare")
    state(workspace, "finish")
    state(workspace, "check")


def test_cleanup_refuses_redirected_paths(workspace, tmp_path_factory):
    outside = tmp_path_factory.mktemp("other-build")
    preserved = touch(outside, "lyrical/file")
    (workspace / "build").symlink_to(outside, target_is_directory=True)
    assert "symlinked" in state(workspace, "prepare", success=False).stderr
    assert preserved.exists()
    state(workspace, "prepare", success=False, distro="../outside")


def test_build_script_only_marks_success_and_help_preserves_output(workspace):
    scripts = workspace / "scripts"
    scripts.mkdir()
    for name in ("build.sh", "build_state.py"):
        shutil.copy2(ROOT / "scripts" / name, scripts / name)
    (scripts / "common.sh").write_text(
        'STACK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)\n'
        'source_ros() { export ROS_DISTRO=lyrical; }\n')
    fake_bin = workspace / "bin"
    fake_bin.mkdir()
    colcon = fake_bin / "colcon"
    colcon.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$STACK_TEST_ARGS"\n'
                      'exit "${STACK_TEST_EXIT:-0}"\n')
    colcon.chmod(0o755)
    arguments = workspace / "args"
    env = dict(os.environ, PATH=f'{fake_bin}:{os.environ["PATH"]}',
               STACK_TEST_ARGS=str(arguments), STACK_TEST_EXIT="7")
    command = ["bash", str(scripts / "build.sh"), "all"]
    failed = subprocess.run(command, env=env, capture_output=True)
    assert failed.returncode == 7
    state(workspace, "check", success=False)
    env["STACK_TEST_EXIT"] = "0"
    subprocess.run(command + ["--parallel-workers", "2"], env=env, check=True, capture_output=True)
    assert "--parallel-workers\n2\n" in arguments.read_text()
    state(workspace, "check")
    cached = touch(workspace, "build/lyrical/package/object.o")
    with (workspace / "build/.agilex-lyrical.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        competing = subprocess.run(command, env=env, capture_output=True, text=True)
        assert competing.returncode != 0
        assert "Another build" in competing.stderr
        assert cached.exists()
    git(workspace, "switch", "-q", "-c", "other")
    subprocess.run(command + ["--help"], env=env, check=True, capture_output=True)
    assert cached.exists()
    state(workspace, "check", success=False)


def test_source_stack_checks_before_sourcing_overlay(workspace):
    scripts = workspace / "scripts"
    scripts.mkdir()
    for name in ("common.sh", "build_state.py"):
        shutil.copy2(ROOT / "scripts" / name, scripts / name)
    state(workspace, "prepare")
    overlay = touch(workspace, "install/lyrical/local_setup.bash")
    sourced = workspace / "sourced"
    overlay.write_text(f'touch "{sourced}"\n')
    command = ['bash', '-c', 'source "$1"; source_ros() { ROS_DISTRO=lyrical; }; source_stack',
               'test', str(scripts / "common.sh")]
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert not sourced.exists()
    state(workspace, "finish")
    subprocess.run(command, check=True, capture_output=True)
    assert sourced.exists()
    sourced.unlink()
    git(workspace, "switch", "-q", "-c", "other")
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert not sourced.exists()
