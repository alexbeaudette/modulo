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


@pytest.mark.parametrize('planner,forward,reverse,floor', [
    ('truck_hybrid_astar', 'speed.max_speed_forward', 'speed.max_speed_reverse', 'speed.min_speed'),
    ('v5_planner', 'maximum_forward_speed_mps', 'maximum_reverse_speed_mps', 'minimum_reference_speed_mps'),
    ('cpp_v5_planner', 'maximum_forward_speed_mps', 'maximum_reverse_speed_mps', 'minimum_reference_speed_mps'),
])
def test_speed_limit_reaches_each_planner_and_its_speed_floor(launch_module, planner, forward, reverse, floor):
    module, Node, directory = launch_module
    parameter_file = directory / 'speed.param.yaml'
    parameter_file.write_text('/**:\n  ros__parameters: {}\n')
    nodes = [a for a in module._setup(configured_context(component='planning', planner=planner,
        trailer='false' if planner == 'truck_hybrid_astar' else 'true',
        max_speed_mps='0.05', planner_param_file=str(parameter_file))) if isinstance(a, Node)]
    assert len(nodes) == 1
    assert nodes[0].parameters[1][forward] == .05
    assert nodes[0].parameters[1][reverse] == .05
    assert nodes[0].parameters[1][floor] == .05


@pytest.mark.parametrize('controller', [
    'truck_mpc', 'truck_lqr', 'truck_trailer_mpc', 'truck_trailer_lqr',
    'thesis_lqr', 'thesis_baseline_mpc', 'thesis_new_mpc',
])
def test_speed_limit_reaches_all_controller_selections(launch_module, controller):
    module, Node, _ = launch_module
    trailer = controller not in ('truck_mpc', 'truck_lqr')
    nodes = [a for a in module._setup(configured_context(controller=controller,
        trailer=str(trailer).lower(), planner='cpp_v5_planner' if trailer else 'truck_hybrid_astar',
        pedestrian_config='disabled', max_speed_mps='0.05')) if isinstance(a, Node)]
    assert len(nodes) == 1
    assert nodes[0].parameters[-1]['max_speed_mps'] == .05
    if controller == 'thesis_new_mpc':
        assert nodes[0].parameters[-1]['stagewise_minimum_moving_speed_mps'] == .05


@pytest.mark.parametrize('component,sim,key', [('sim', 'true', 'max_speed'), ('can', 'false', 'max_speed_mps')])
def test_speed_limit_reaches_the_simulator_or_can_driver(launch_module, component, sim, key):
    module, Node, _ = launch_module
    nodes = [a for a in module._setup(configured_context(component=component, sim=sim,
        max_speed_mps='0.2', can_interface='can1', receive_only='true')) if isinstance(a, Node)]
    assert len(nodes) == 1
    assert nodes[0].parameters[-1][key] == .2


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


def test_unsupported_planner_fails_preflight(launch_module):
    module, _, _ = launch_module
    with pytest.raises(RuntimeError, match='pedestrian protection requires'):
        module._setup(configured_context(planner='straight_line_planner'))


@pytest.mark.parametrize('controller', ['truck_mpc', 'truck_lqr', 'truck_trailer_mpc',
    'truck_trailer_lqr', 'thesis_lqr', 'thesis_baseline_mpc', 'thesis_new_mpc'])
@pytest.mark.parametrize('planner', ['v5_planner', 'cpp_v5_planner'])
def test_every_controller_gets_guard_and_one_supervisor(launch_module, controller, planner):
    module, Node, directory = launch_module
    trailer = controller not in ('truck_mpc', 'truck_lqr')
    (directory / f'{planner}.param.yaml').write_text('/**:\n  ros__parameters:\n    l1c: 0.28\n    l2: 2.75\n')
    nodes = [a for a in module._setup(configured_context(controller=controller,
        trailer=str(trailer).lower(), planner=planner if trailer else 'truck_hybrid_astar')) if isinstance(a, Node)]
    assert [n.executable for n in nodes] == ['pedestrian_supervisor', controller]
    assert nodes[1].parameters[-1]['pedestrian_safety_enabled']
    assert nodes[0].parameters[0]['trailer'] is trailer
    if trailer:
        assert nodes[0].parameters[0]['hitch_offset'] == .28
        assert nodes[0].parameters[0]['trailer_wheelbase'] == 2.75


@pytest.mark.parametrize('disabled', ['', 'disabled'])
@pytest.mark.parametrize('component', ['control', 'planning'])
def test_robot_motion_can_launch_without_protection(launch_module, disabled, component):
    module, Node, _ = launch_module
    nodes = [a for a in module._setup(configured_context(
        sim='false', pedestrian_config=disabled, component=component)) if isinstance(a, Node)]
    assert len(nodes) == 1
    assert nodes[0].executable == ('truck_mpc' if component == 'control' else 'truck_hybrid_astar_node')
    assert not any(p.get('pedestrian_safety_enabled') for p in nodes[0].parameters if isinstance(p, dict))


def test_simulation_config_cannot_enable_robot_deployment(launch_module):
    module, _, _ = launch_module
    with pytest.raises(RuntimeError, match='deployment'):
        module._setup(configured_context(sim='false'))


def test_wildcard_geometry_and_node_override_match_actual_parameters(launch_module):
    module, _, directory = launch_module
    path = directory / 'params.yaml'
    path.write_text('/**:\n  ros__parameters:\n    vehicle:\n      length: 1.4\n      width: 0.8\n/planner:\n  ros__parameters:\n    vehicle.width: 0.9\n')
    assert module._pedestrian_truck_body(path) == dict(truck_length=1.4, truck_width=.9, truck_rear_overhang=.15,
                                                     planner_collision_margin=.10)
    path.write_text('/unknown_namespace/planner:\n  ros__parameters: {}\n')
    with pytest.raises(RuntimeError, match='parameter sections'):
        module._pedestrian_truck_body(path)


@pytest.mark.parametrize('trailer', [False, True])
def test_supervisor_uses_selected_planner_margin_including_node_overrides(launch_module, trailer):
    module, Node, directory = launch_module
    path = directory / 'custom.yaml'
    key = 'collision_margin' if trailer else 'planner.collision_margin'
    path.write_text(f'/**:\n  ros__parameters:\n    {key}: 0.08\n/planner:\n  ros__parameters:\n    {key}: 0.12\n')
    nodes = [a for a in module._setup(configured_context(trailer=str(trailer).lower(),
        planner='auto', planner_param_file=str(path))) if isinstance(a, Node)]
    assert nodes[0].parameters[0]['planner_collision_margin'] == .12
    if trailer:
        planning = [a for a in module._setup(configured_context(component='planning', trailer='true',
                    planner='auto', planner_param_file=str(path))) if isinstance(a, Node)]
        assert planning[0].package == 'cpp_v5_planner'
