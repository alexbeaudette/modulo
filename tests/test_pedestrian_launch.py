"""Exercise actual launch composition without starting ROS or hardware."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from agilex_bringup import pedestrian_node

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launch_module(monkeypatch, tmp_path):
    class Configuration:
        def __init__(self, name, default=None):
            self.name, self.default = name, default

        def perform(self, context):
            return context.launch_configurations.get(self.name, self.default)

    class Node:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    for name in ('ament_index_python', 'ament_index_python.packages', 'launch', 'launch.actions',
                 'launch.event_handlers', 'launch.events', 'launch.substitutions', 'launch_ros',
                 'launch_ros.actions'):
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules['ament_index_python.packages'].get_package_share_directory = lambda package: str(tmp_path)
    sys.modules['launch'].LaunchDescription = list
    for name in ('DeclareLaunchArgument', 'EmitEvent', 'LogInfo', 'OpaqueFunction', 'RegisterEventHandler', 'SetEnvironmentVariable'):
        setattr(sys.modules['launch.actions'], name, lambda **kwargs: NS(**kwargs))
    sys.modules['launch.event_handlers'].OnProcessExit = lambda **kwargs: NS(**kwargs)
    sys.modules['launch.events'].Shutdown = lambda **kwargs: NS(**kwargs)
    sys.modules['launch.substitutions'].LaunchConfiguration = Configuration
    sys.modules['launch_ros.actions'].Node = Node
    sys.modules['launch_ros.actions'].SetParameter = lambda **kwargs: NS(**kwargs)
    spec = importlib.util.spec_from_file_location('pedestrian_test_launch', ROOT / 'src/bringup/agilex_bringup/launch/agilex.launch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, '_supervise', lambda actions: actions)
    monkeypatch.setattr(module, '_resolve_map', lambda name: tmp_path)
    monkeypatch.setattr(module, '_share', lambda package, *parts: str(tmp_path.joinpath(*parts)))
    monkeypatch.setattr(pedestrian_node, 'load_runtime_config', lambda *args, **kwargs: ({'deployment': 'simulation'}, None))
    (tmp_path / 'lanelet2_map.osm').write_text('<osm/>')
    (tmp_path / 'truck_hybrid_astar.param.yaml').write_text('/**:\n  ros__parameters:\n    vehicle:\n      length: 1.23\n      width: 0.81\n      rear_overhang: 0.17\n')
    return module, Node, tmp_path


def context(**changes):
    return NS(launch_configurations=dict(component='control', sim='true', trailer='false', planner='truck_hybrid_astar',
        controller='auto', map='current', pedestrian_config='/experiment.json', planner_param_file='',
        rviz='false', **changes))


def configured_context(**changes):
    ctx = context()
    ctx.launch_configurations.update(changes)
    return ctx


def test_control_component_starts_one_supervisor_and_guard_with_resolved_body(launch_module):
    module, Node, _ = launch_module
    nodes = [a for a in module._setup(context()) if isinstance(a, Node)]
    assert [n.executable for n in nodes] == ['pedestrian_supervisor', 'truck_mpc']
    assert nodes[0].parameters[0]['truck_length'] == 1.23
    assert nodes[0].parameters[0]['truck_width'] == .81
    assert nodes[0].parameters[0]['truck_rear_overhang'] == .17
    assert nodes[1].parameters[-1]['pedestrian_safety_enabled'] is True


def test_planning_component_enables_guard_without_duplicate_supervisor(launch_module):
    module, Node, _ = launch_module
    nodes = [a for a in module._setup(configured_context(component='planning')) if isinstance(a, Node)]
    assert len(nodes) == 1
    assert nodes[0].executable == 'truck_hybrid_astar_node'
    assert nodes[0].parameters[-1] == {'pedestrian_safety_enabled': True}


def test_disabled_config_preserves_single_unguarded_controller(launch_module):
    module, Node, _ = launch_module
    nodes = [a for a in module._setup(configured_context(pedestrian_config='')) if isinstance(a, Node)]
    assert [n.executable for n in nodes] == ['truck_mpc']
    assert 'pedestrian_safety_enabled' not in nodes[0].parameters[-1]


def test_explicit_disable_sentinel_overrides_inherited_environment(launch_module, monkeypatch):
    module, Node, _ = launch_module
    monkeypatch.setenv('AGILEX_PEDESTRIAN_CONFIG', '/inherited.json')
    nodes = [a for a in module._setup(configured_context(pedestrian_config='disabled')) if isinstance(a, Node)]
    assert [n.executable for n in nodes] == ['truck_mpc']
    assert 'pedestrian_safety_enabled' not in nodes[0].parameters[-1]


@pytest.mark.parametrize('change', [dict(trailer='true', planner='v5_planner'),
    dict(controller='truck_lqr'), dict(planner='straight_line_planner')])
def test_unsupported_combinations_fail_preflight(launch_module, change):
    module, _, _ = launch_module
    with pytest.raises(RuntimeError, match='pedestrian control currently requires'):
        module._setup(configured_context(**change))


def test_simulation_config_cannot_enable_robot_deployment(launch_module):
    module, _, _ = launch_module
    with pytest.raises(RuntimeError, match='deployment'):
        module._setup(configured_context(sim='false'))


def test_wildcard_geometry_and_node_override_match_actual_parameters(launch_module):
    module, _, directory = launch_module
    path = directory / 'params.yaml'
    path.write_text('/**:\n  ros__parameters:\n    vehicle:\n      length: 1.4\n      width: 0.8\n/planner:\n  ros__parameters:\n    vehicle.width: 0.9\n')
    assert module._pedestrian_truck_body(path) == dict(truck_length=1.4, truck_width=.9, truck_rear_overhang=.15)
    path.write_text('/unknown_namespace/planner:\n  ros__parameters: {}\n')
    with pytest.raises(RuntimeError, match='parameter sections'):
        module._pedestrian_truck_body(path)
