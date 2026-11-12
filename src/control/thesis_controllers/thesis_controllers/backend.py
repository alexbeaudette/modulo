"""Public shared cores only: no copied LQR/MPC equations or optimizer code."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from truck_lqr.core import Limits, wrap

NAMES = ("thesis_lqr", "thesis_baseline_mpc", "thesis_new_mpc")


def require_fresh_command(elapsed_s, now_s, input_stamps, maximum_age_s):
    """Reject late calculations and stale or clock-inconsistent measurements."""
    ages = [now_s - stamp for stamp in input_stamps]
    if not np.isfinite([elapsed_s, now_s, maximum_age_s, *ages]).all() or (
        elapsed_s < 0
        or elapsed_s > maximum_age_s
        or any(age < 0 or age > maximum_age_s for age in ages)
    ):
        raise TimeoutError(
            "computed command/state exceeded command-age limit; command discarded"
        )


def config_directory():
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("thesis_controllers")) / "config"


def verify_mpc_identity(directory):
    """Reject another installed MPC version rather than changing experiments."""
    import four_state_mpc

    base = Path(four_state_mpc.__file__).resolve().parent
    identity = json.loads((Path(directory) / "core_identity.json").read_text())
    for relative, expected in identity["four_state_mpc"].items():
        path = base / relative
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(
                f"Thesis MPC source mismatch: {relative}. Install the frozen "
                "deployment wheel described in thesis_controllers/README.md."
            )
    return {"module_root": str(base), "identity": identity}


def verify_lqr_identity(directory):
    import thesis_lqr

    base = Path(thesis_lqr.__file__).resolve().parent
    identity = json.loads((Path(directory) / "core_identity.json").read_text())
    for relative, expected in identity["thesis_lqr"].items():
        path = base / relative
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(
                f"Thesis LQR source mismatch: {relative}. Install the frozen "
                "deployment wheel described in thesis_controllers/README.md."
            )
    return {"module_root": str(base), "identity": identity["thesis_lqr"]}


def mpc_profile(name, limits, geometry, directory=None):
    """Frozen simulation settings with explicit measured-platform overrides."""
    from four_state_mpc import FourStateMpcConfig

    directory = Path(directory) if directory is not None else config_directory()
    identity = verify_mpc_identity(directory)
    profile = json.loads((directory / "simulation_profiles.json").read_text())[name]
    data = profile["controller_config"].copy()
    data.update(
        geom=geometry,
        Ts=limits.dt,
        umin=-limits.max_steering,
        umax=limits.max_steering,
        max_steer_rate_radps=min(
            limits.max_steering_rate, data["max_steer_rate_radps"]
        ),
        V1_max_abs_mps=limits.max_speed,
        V1_rate_max_mps2=limits.max_acceleration,
    )
    for key, value in data.items():
        if isinstance(value, list):
            data[key] = np.asarray(value, dtype=float)
    config = FourStateMpcConfig(**data)
    return config, profile, identity


@dataclass
class ControlResult:
    delta: float
    speed: float
    raw_delta: float
    raw_speed: float
    debug: dict


class ThesisBackend:
    """One formulation choice, with the robot's geometry supplied explicitly."""

    def __init__(
        self,
        name,
        limits=None,
        *,
        hitch_offset=0.28,
        trailer_length=2.75,
        max_articulation_rad=1.1999138607461013,
        directory=None,
    ):
        if name not in NAMES:
            raise ValueError(f"Unknown thesis controller: {name}")
        self.name = name
        self.config = limits or Limits(
            max_steering_rate=float(np.deg2rad(20)), gain_floor=0.1
        )
        self.hitch_offset, self.trailer_length = (
            float(hitch_offset),
            float(trailer_length),
        )
        self.max_articulation_rad = float(max_articulation_rad)
        if not np.isfinite(
            [hitch_offset, trailer_length, max_articulation_rad]
        ).all() or (
            hitch_offset < 0
            or trailer_length <= hitch_offset
            or not 0 < max_articulation_rad < np.pi / 2
        ):
            raise ValueError(
                "Invalid measured rearward-hitch geometry/articulation limit"
            )
        self.directory = directory
        self.identity = {}
        self._create_controller()

    def _create_controller(self):
        if self.name == "thesis_lqr":
            from thesis_lqr import (
                ArticulatedLQRController,
                LQRConfig,
                TrackingGeometry,
                TwoInputConfig,
            )

            c = self.config
            steering = LQRConfig(
                sample_time=c.dt,
                steering_limit=c.max_steering,
                steering_rate_limit=min(c.max_steering_rate, float(np.deg2rad(20))),
                speed_min=c.gain_floor,
                speed_max=max(2.0, c.max_speed),
            )
            self.controller = ArticulatedLQRController(
                TrackingGeometry(c.wheelbase, -self.hitch_offset, self.trailer_length),
                TwoInputConfig(q_longitudinal=1.0, r_speed=1.0, lateral=steering),
            )
            directory = (
                self.directory if self.directory is not None else config_directory()
            )
            self.identity = verify_lqr_identity(directory)
            self.profile = {
                "formulation": "articulated_moving_frame_zoh_dare",
                "parameters": asdict(self.controller.config),
            }
            return
        from four_state_mpc import (
            ErrorStateV1MpcController,
            ExperimentalKinematicMpc,
            Geometry,
        )

        config, self.profile, self.identity = mpc_profile(
            self.name,
            self.config,
            Geometry(self.config.wheelbase, -self.hitch_offset, self.trailer_length),
            self.directory,
        )
        self.mpc_config = config
        self.controller = (
            ErrorStateV1MpcController(self.mpc_config)
            if self.name == "thesis_baseline_mpc"
            else ExperimentalKinematicMpc(
                self.mpc_config,
                maximum_articulation=self.max_articulation_rad,
                **self.profile["constructor"],
            )
        )

    def reset(self):
        # A new controller discards optimizer warm history after lost feedback.
        self._create_controller()

    def tracking_point(self, state):
        x, y, psi1, psi2 = np.asarray(state, dtype=float)[:4]
        return np.array(
            [
                x
                - self.hitch_offset * np.cos(psi1)
                - self.trailer_length * np.cos(psi2),
                y
                - self.hitch_offset * np.sin(psi1)
                - self.trailer_length * np.sin(psi2),
            ]
        )

    @staticmethod
    def reference_position(row):
        return np.asarray(row, dtype=float)[3:5]

    def physical_state(self, state):
        return np.r_[self.tracking_point(state), state[3], wrap(state[2] - state[3])]

    def station_speed(self, row, signed_speed):
        gamma = wrap(row[2] - row[5])
        factor = np.cos(gamma) + self.hitch_offset / self.config.wheelbase * np.tan(
            row[7]
        ) * np.sin(gamma)
        return abs(signed_speed * factor)

    def evaluate(
        self,
        state,
        row,
        previous,
        *,
        path=None,
        preview=None,
        speed_limit=None,
        gain_speed=None,
    ):
        q = self.physical_state(state)
        if not np.isfinite(np.r_[state, row, previous]).all():
            raise ValueError("Nonfinite controller state/reference/history")
        if (
            abs(q[3]) > self.max_articulation_rad
            or abs(wrap(row[2] - row[5])) > self.max_articulation_rad
        ):
            raise ValueError("Measured/planned articulation exceeds the physical limit")
        if self.name == "thesis_lqr":
            from thesis_lqr import (
                ArticulatedReferenceState,
                TrailerState,
                govern_reference,
            )

            reference = ArticulatedReferenceState(
                row[3], row[4], row[5], row[6], wrap(row[2] - row[5]), row[7]
            )
            measured = TrailerState(q[0], q[1], state[2], state[3])
            governed = govern_reference(measured, reference, self.controller.config)
            self.last_lqr_reference = governed.reference
            ceiling = governed.speed_ceiling_mps
            if speed_limit is not None:
                ceiling = min(ceiling, speed_limit)
            options = {} if gain_speed is None else {"gain_speed_mps": gain_speed}
            out = self.controller.command(
                measured,
                governed.reference,
                speed_magnitude_limit=ceiling,
                previous_delta=previous[0],
                **options,
            )
            return ControlResult(
                out.delta,
                out.V1,
                out.delta_raw,
                out.speed_raw,
                {"errors": [out.e_s, out.e_y, out.e_psi, out.e_gamma], **out.debug},
            )
        if self.name == "thesis_baseline_mpc":
            output = self.controller.step(
                q, previous, row[6], path, 0, measured_V1=state[4]
            )
        else:
            output = self.controller.step(q, previous, preview, measured_V1=state[4])
        status = str(output.debug.get("solver_status", "unknown"))
        if not status.lower().startswith("solved"):
            raise ValueError(f"MPC solve failed: {status}")
        return ControlResult(
            float(output.command.delta),
            float(output.command.V1),
            float(output.command.delta),
            float(output.command.V1),
            dict(output.debug),
        )

    def provenance(self):
        return {
            "controller": self.name,
            "robot_limits": asdict(self.config),
            "geometry": {
                "L1": self.config.wheelbase,
                "L1c": -self.hitch_offset,
                "L2": self.trailer_length,
            },
            "max_articulation_rad": self.max_articulation_rad,
            "source": self.identity,
            "effective_controller_config": asdict(self.controller.config),
            "profile": self.profile,
        }
