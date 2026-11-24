"""Local implementations match the recorded simulation equations and commands.

The source-integrity check runs in a standalone AgileX installation. Optional
cross-package comparisons run where the original simulation packages exist.
"""

import json
from dataclasses import fields, is_dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from thesis_controllers.core import lqr as local_lqr
from thesis_controllers.core import mpc as local_mpc

CORE = Path(local_lqr.__file__).resolve().parent.parent
PROFILES = CORE.parents[1] / "config/simulation_profiles.json"


def test_local_implementations_match_recorded_simulation_sources():
    origin = json.loads((CORE / "ORIGIN.json").read_text())
    for record in origin["files"]:
        content = (CORE / record["local_path"]).read_bytes().replace(b"\r\n", b"\n")
        checksum = sha256(content).hexdigest()
        assert checksum == record["local_lf_sha256"]
        if record["changes"] == "none":
            assert checksum == record["source_lf_sha256"]
    assert len(list((CORE / "mpc").glob("*.py"))) == 17
    assert len(list((CORE / "lqr").glob("*.py"))) == 4


def simulation_package(name):
    package = pytest.importorskip(
        name, reason="Original simulation package is optional for parity checks"
    )
    prefix = "lqr" if name == "thesis_lqr" else "mpc"
    origin = json.loads((CORE / "ORIGIN.json").read_text())
    for record in origin["files"]:
        path = Path(record["local_path"])
        if path.parts[0] != prefix or record["changes"] != "none":
            continue
        source = Path(package.__file__).resolve().parent / path.name
        if (
            not source.is_file()
            or sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            != record["source_lf_sha256"]
        ):
            pytest.fail(
                f"Installed {name} source drift at {path.name}; "
                "compare against the current simulation and refresh ORIGIN.json"
            )
    return package


def test_installed_simulation_source_drift_fails_instead_of_skipping(tmp_path, monkeypatch):
    from types import SimpleNamespace

    origin = json.loads((CORE / "ORIGIN.json").read_text())
    for record in origin["files"]:
        path = Path(record["local_path"])
        if path.parts[0] == "mpc" and record["changes"] == "none":
            (tmp_path / path.name).write_bytes((CORE / path).read_bytes())
    drifted = tmp_path / "experimental_mpc.py"
    drifted.write_bytes(drifted.read_bytes() + b"\n# Simulated upstream source drift\n")
    package = SimpleNamespace(__file__=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(pytest, "importorskip", lambda *args, **kwargs: package)
    with pytest.raises(pytest.fail.Exception, match="source drift at experimental_mpc.py"):
        simulation_package("four_state_mpc")


def reference(direction, delta, *, count=401, dt=0.05):
    """Independent constant-steering equilibrium trajectory, explicit gear."""
    speed, l1, hitch, l2 = direction * 0.5, 2.95, 0.127, 10.0
    curvature = np.tan(delta) / l1
    gamma = np.arcsin(
        l2 * curvature / np.sqrt(1 + (hitch * curvature) ** 2)
    ) - np.arctan(hitch * curvature)
    omega = speed * curvature
    trailer_speed = speed * (np.cos(gamma) - hitch / l1 * np.tan(delta) * np.sin(gamma))
    times = np.arange(count) * dt
    theta = omega * times - gamma
    if abs(omega) < 1e-12:
        x, y = trailer_speed * times, np.zeros(count)
    else:
        x = trailer_speed / omega * (np.sin(theta) - np.sin(-gamma))
        y = -trailer_speed / omega * (np.cos(theta) - np.cos(-gamma))
    positions = np.column_stack((x, y, theta, np.full(count, gamma)))
    controls = np.tile([delta, speed], (count - 1, 1))
    station = np.arange(count) * abs(trailer_speed) * dt
    return positions, controls, station


def mpc_config(package, selection):
    profile = json.loads(PROFILES.read_text())[selection]
    data = profile["controller_config"].copy()
    data["geom"] = package.Geometry(**data["geom"])
    for key, value in data.items():
        if isinstance(value, list):
            data[key] = np.array(value)
    return package.FourStateMpcConfig(**data), profile["constructor"]


class CaptureSolver:
    def __init__(self, solver):
        self.solver, self.problems = solver, []

    def solve(self, problem):
        self.problems.append(problem)
        return self.solver.solve(problem)


def compare_qp(left, right):
    for field in fields(left):
        actual, expected = getattr(left, field.name), getattr(right, field.name)
        if is_dataclass(actual):
            compare_qp(actual, expected)
            continue
        if hasattr(actual, "toarray"):
            actual, expected = actual.toarray(), expected.toarray()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("delta", [0.0, 0.04])
@pytest.mark.parametrize("selection", ["thesis_baseline_mpc", "thesis_new_mpc"])
def test_local_mpc_qp_and_repeated_commands_match_simulation(
    selection, direction, delta
):
    original = simulation_package("four_state_mpc")
    positions, controls, station = reference(direction, delta)
    configs = [mpc_config(package, selection) for package in (local_mpc, original)]
    problems = [[], []]
    controllers, paths = [], []
    for index, (package, (config, constructor)) in enumerate(
        zip((local_mpc, original), configs)
    ):
        if selection == "thesis_baseline_mpc":
            controller = package.ErrorStateV1MpcController(config)
            controller.solver = CaptureSolver(controller.solver)
            problems[index] = controller.solver.problems
        else:

            def observer(phase, payload, destination=problems[index]):
                if phase == "assembled":
                    destination.append(payload["problem"])

            controller = package.ExperimentalKinematicMpc(
                config, qp_observer=observer, **constructor
            )
        controllers.append(controller)
        paths.append(
            package.PathReference(
                positions[:, 0],
                positions[:, 1],
                positions[:, 2],
                station,
                np.gradient(positions[:, 2], station) * direction,
                np.full(len(station), direction),
                np.ones(len(station)),
                gamma=positions[:, 3],
            )
        )
    state = positions[0].copy()
    state[1] += 0.02
    state[2] += 0.005
    previous = np.array([delta, direction * 0.5])
    for _ in range(3):
        results = []
        for controller, path in zip(controllers, paths):
            if selection == "thesis_baseline_mpc":
                result = controller.step(
                    state, previous, direction * 0.5, path, measured_V1=direction * 0.5
                )
            else:
                preview = {
                    "positions": positions[:41].copy(),
                    "controls": controls[:40].copy(),
                    "direction": direction,
                    "speed_transition": np.ones(40, dtype=bool),
                }
                result = controller.step(
                    state, previous, preview, measured_V1=direction * 0.5
                )
            assert result.debug["solver_status"].lower().startswith("solved")
            results.append(result)
        np.testing.assert_allclose(
            [results[0].command.delta, results[0].command.V1],
            [results[1].command.delta, results[1].command.V1],
            rtol=0,
            atol=1e-11,
        )
        compare_qp(problems[0][-1], problems[1][-1])
        previous = np.array([results[0].command.delta, results[0].command.V1])


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("delta", [0.0, 0.04])
def test_local_lqr_gains_governor_and_history_match_simulation(direction, delta):
    original = simulation_package("thesis_lqr")
    positions, _, _ = reference(direction, delta)
    controllers = []
    for package in (local_lqr, original):
        controllers.append(
            package.ArticulatedLQRController(
                package.TrackingGeometry(2.95, 0.127, 10.0),
                package.TwoInputConfig(1.0, 1.0, package.LQRConfig(sample_time=0.05)),
            )
        )
    point = positions[0]
    previous = 0.0
    for _ in range(3):
        commands = []
        for package, controller in zip((local_lqr, original), controllers):
            state = package.TrailerState(
                point[0], point[1] + 0.05, point[2] + point[3] + 0.01, point[2]
            )
            nominal = package.ArticulatedReferenceState(
                *point[:3], direction * 0.5, point[3], delta
            )
            governed = package.govern_reference(state, nominal, controller.config)
            commands.append(
                controller.command(
                    state,
                    governed.reference,
                    speed_magnitude_limit=governed.speed_ceiling_mps,
                    previous_delta=previous,
                )
            )
        np.testing.assert_allclose(
            commands[0].gain, commands[1].gain, rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            [commands[0].delta, commands[0].V1, commands[0].e_s, commands[0].e_gamma],
            [commands[1].delta, commands[1].V1, commands[1].e_s, commands[1].e_gamma],
            rtol=0,
            atol=1e-13,
        )
        previous = commands[0].delta
