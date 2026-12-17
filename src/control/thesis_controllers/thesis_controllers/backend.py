"""Connect the repository-local numerical controllers to AgileX state inputs."""

import json
from dataclasses import asdict, dataclass, replace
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
            "computed command/state exceeded command-age limit; command discarded; "
            f"compute_s={elapsed_s:.6f}, input_ages_s={ages}, maximum_s={maximum_age_s:.6f}"
        )


def config_directory():
    from ament_index_python.packages import get_package_share_directory

    return Path(get_package_share_directory("thesis_controllers")) / "config"


def local_core_provenance(package):
    """Record the numerical source actually used for the experiment."""
    base = Path(package.__file__).resolve().parent
    return {
        "module_root": str(base),
        "source_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in sorted(base.glob("*.py"))
        },
    }


def mpc_profile(name, limits, geometry, directory=None):
    """Frozen simulation settings with explicit measured-platform overrides."""
    from .core import mpc
    from .core.mpc import FourStateMpcConfig

    directory = Path(directory) if directory is not None else config_directory()
    identity = local_core_provenance(mpc)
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
        V1_min_abs_mps=min(data["V1_min_abs_mps"], limits.max_speed),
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
        max_articulation_rad=np.deg2rad(80.0),
        baseline_use_planned_references=False,
        stagewise_options=None,
        minimum_moving_speed_mps=None,
        steering_reference_weight=None,
        steering_increment_weight=None,
        directory=None,
    ):
        if name not in NAMES:
            raise ValueError(f"Unknown thesis controller: {name}")
        self.name = name
        if baseline_use_planned_references and name != "thesis_baseline_mpc":
            raise ValueError("Planned baseline references require the baseline MPC")
        self.baseline_use_planned_references = baseline_use_planned_references
        self.config = limits or Limits(
            max_steering_rate=float(np.deg2rad(20)), gain_floor=0.1
        )
        self.hitch_offset, self.trailer_length = (
            float(hitch_offset),
            float(trailer_length),
        )
        self.max_articulation_rad = float(max_articulation_rad)
        if minimum_moving_speed_mps is not None and (
            not np.isfinite(minimum_moving_speed_mps)
            or not 0 < minimum_moving_speed_mps <= self.config.max_speed
        ):
            raise ValueError("moving speed floor must be positive and within the speed limit")
        self.minimum_moving_speed_mps = minimum_moving_speed_mps
        self.steering_reference_weight = steering_reference_weight
        self.steering_increment_weight = steering_increment_weight
        for weight in (steering_reference_weight, steering_increment_weight):
            if weight is not None and (not np.isfinite(weight) or weight < 0):
                raise ValueError("Steering weights must be finite and nonnegative")
        if name != "thesis_new_mpc" and any(
            weight is not None
            for weight in (steering_reference_weight, steering_increment_weight)
        ):
            raise ValueError("Steering weight overrides require the stagewise MPC")
        self.stagewise_options = dict(stagewise_options or {})
        if set(self.stagewise_options) - {
            "fast_assembly", "qp_formulation", "solver_reuse_workspace", "terminal_cost",
            "solver_backend", "longitudinal_weight",
        }:
            raise ValueError("Unknown robot stagewise option")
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
            from .core import lqr
            from .core.lqr import (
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
                # Keep the gain grid intact below its first sample. The
                # reference and command may still be slower than that sample.
                speed_min=max(LQRConfig.speed_min, c.gain_floor),
                speed_max=max(2.0, c.max_speed),
            )
            self.controller = ArticulatedLQRController(
                TrackingGeometry(c.wheelbase, -self.hitch_offset, self.trailer_length),
                TwoInputConfig(q_longitudinal=1.0, r_speed=1.0, lateral=steering),
            )
            self.identity = local_core_provenance(lqr)
            self.profile = {
                "formulation": "articulated_moving_frame_zoh_dare",
                "parameters": asdict(self.controller.config),
            }
            return
        from .core.mpc import (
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
        if self.baseline_use_planned_references:
            config = replace(config, gamma_reference_source="rolling_plan")
        if self.name == "thesis_new_mpc" and self.minimum_moving_speed_mps is not None:
            config = replace(config, V1_min_abs_mps=float(self.minimum_moving_speed_mps))
        if self.steering_reference_weight is not None:
            r = config.R_v1.copy()
            r[0, 0] = float(self.steering_reference_weight)
            config = replace(config, R=r[0, 0], R_v1=r)
        if self.steering_increment_weight is not None:
            p = config.P_v1.copy()
            p[0, 0] = float(self.steering_increment_weight)
            config = replace(config, P=p[0, 0], P_v1=p)
        # Build the horizon and its Riccati terminal value with the same costs.
        # Rebuild from the frozen profile on reset so the robot costs persist.
        self.mpc_config = config
        self.effective_constructor = dict(self.profile["constructor"])
        if self.name == "thesis_new_mpc":
            self.effective_constructor.update(self.stagewise_options)
        self.controller = (
            ErrorStateV1MpcController(self.mpc_config)
            if self.name == "thesis_baseline_mpc"
            else ExperimentalKinematicMpc(
                self.mpc_config,
                maximum_articulation=self.max_articulation_rad,
                **self.effective_constructor,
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
        pedestrian_speed_limit=None,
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
            from .core.lqr import (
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
        saved_config = self.controller.config
        ceilings = [saved_config.V1_max_abs_mps]
        for ceiling in (speed_limit, pedestrian_speed_limit):
            if ceiling is not None:
                if not np.isfinite(ceiling) or ceiling < 0:
                    raise ValueError("MPC speed ceiling must be finite and nonnegative")
                ceilings.append(float(ceiling))
        cap = min(ceilings)
        if cap < saved_config.V1_max_abs_mps:
            self.controller.config = replace(saved_config, V1_max_abs_mps=cap,
                V1_min_abs_mps=min(saved_config.V1_min_abs_mps, cap))
        try:
            if self.name == "thesis_baseline_mpc":
                if self.baseline_use_planned_references and (path is None or path.gamma is None):
                    raise ValueError("Planned baseline references require path articulation")
                output = self.controller.step(
                    q, previous, row[6], path, 0, measured_V1=state[4],
                    planned_steering_rad=float(row[7]) if self.baseline_use_planned_references else None,
                )
            else:
                output = self.controller.step(q, previous, preview, measured_V1=state[4])
        finally:
            self.controller.config = saved_config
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
        from importlib.metadata import version

        solver = getattr(self.controller, "solver", None)
        solver_backend = getattr(solver, "backend", "osqp") if solver is not None else None
        return {
            "controller": self.name,
            "baseline_use_planned_references": self.baseline_use_planned_references,
            "robot_limits": asdict(self.config),
            "geometry": {
                "L1": self.config.wheelbase,
                "L1c": -self.hitch_offset,
                "L2": self.trailer_length,
            },
            "max_articulation_rad": self.max_articulation_rad,
            "source": self.identity,
            "effective_controller_config": asdict(self.controller.config),
            "effective_constructor": getattr(self, "effective_constructor", None),
            "minimum_moving_speed_mps": self.minimum_moving_speed_mps,
            "solver_backend": solver_backend,
            "solver_package_version": version(solver_backend) if solver_backend else None,
            "profile": self.profile,
        }
