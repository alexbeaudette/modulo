"""Run all numerical controllers with ROS and external thesis imports blocked."""

import os
import subprocess
import sys
import textwrap


def test_all_numerical_controllers_run_without_ros_or_external_thesis_packages(tmp_path):
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys

        blocked = {
            'rclpy', 'ament_index_python', 'four_state_mpc', 'thesis_lqr',
            'truck_lqr', 'truck_trailer_lqr',
        }

        class BlockExternalPackages(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in blocked:
                    raise ImportError('Standalone controller imported ' + fullname)

        sys.meta_path.insert(0, BlockExternalPackages())

        import numpy as np
        from thesis_controllers.core.lqr import (
            ArticulatedLQRController, ArticulatedReferenceState, LQRConfig,
            TrackingGeometry, TrailerState, TwoInputConfig,
        )
        from thesis_controllers.core.mpc import (
            ErrorStateV1MpcController, ExperimentalKinematicMpc,
            FourStateMpcConfig, Geometry, PathReference,
        )

        lqr = ArticulatedLQRController(
            TrackingGeometry(.65, -.28, 2.75),
            TwoInputConfig(1., 1., LQRConfig(sample_time=.05)),
        )
        command = lqr.command(
            TrailerState(0., .02, 0., 0.),
            ArticulatedReferenceState(0., 0., 0., .3, 0., 0.),
            speed_magnitude_limit=.5,
        )
        assert np.isfinite([command.delta, command.V1]).all()

        config = FourStateMpcConfig(
            geom=Geometry(.65, -.28, 2.75), enable_start_end_V1_profile=False,
        )
        station = np.linspace(0., 5., 101)
        zero = np.zeros_like(station)
        path = PathReference(
            station, zero, zero, station, zero,
            np.ones_like(station), np.ones_like(station), gamma=zero,
        )
        state = np.array([0., .02, 0., 0.])
        previous = np.array([0., .3])
        baseline = ErrorStateV1MpcController(config)
        output = baseline.step(state, previous, .3, path, 0, measured_V1=.3)
        assert output.debug['solver_status'].lower().startswith('solved')

        positions = np.zeros((config.N + 1, 4))
        positions[:, 0] = np.arange(config.N + 1) * .3 * config.Ts
        preview = {
            'positions': positions,
            'controls': np.tile([0., .3], (config.N, 1)),
            'direction': 1,
            'speed_transition': np.ones(config.N, dtype=bool),
        }
        new_mpc = ExperimentalKinematicMpc(config, maximum_articulation=1.2)
        output = new_mpc.step(state, previous, preview, measured_V1=.3)
        assert output.debug['solver_status'].lower().startswith('solved')
        assert not any(name.split('.')[0] in blocked for name in sys.modules)
        print('All three standalone controllers computed finite commands')
        """
    )
    environment = os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=environment,
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "All three standalone controllers" in result.stdout
