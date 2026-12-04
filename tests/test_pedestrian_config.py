"""Exact-map/alignment binding and explicit runtime settings, without ROS."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

from agilex_bringup.pedestrian_node import create_node_class, load_runtime_config
from agilex_bringup.pedestrian_runtime import PedestrianRuntime, RoutePoint, TruckBody
from agilex_bringup.pedestrian_source import PedestrianDecoder, PedestrianSnapshot

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "src/bringup/agilex_bringup/config/pedestrian.example.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def files(tmp_path):
    map_file = tmp_path / "lanelet2_map.osm"
    map_file.write_text("<osm version='0.6'/>")
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps(dict(schema="agilex.pedestrian_alignment.v1", target_frame="map",
        map_name="generated/current", source_frame="ground_aligned_3", x=2., y=3., yaw=.2,
        rmse_m=.1, max_error_m=.2, physical_validation="verified")))
    settings = json.loads(TEMPLATE.read_text())
    settings.update(map_id="generated/current", map_sha256=digest(map_file),
                    alignment_path="alignment.json", alignment_sha256=digest(alignment),
                    source_url="http://lab:8765/human-presence")
    configuration = tmp_path / "pedestrian.json"
    configuration.write_text(json.dumps(settings))
    return configuration, map_file, alignment, settings


def load(files):
    configuration, map_file, _, _ = files
    return load_runtime_config(configuration, map_id="generated/current", map_file=map_file)


def write_settings(files):
    files[0].write_text(json.dumps(files[3]))


def test_template_can_be_bound_to_exact_local_map_and_relative_alignment(files):
    settings, policy = load(files)
    assert settings["alignment_path"] == str(files[2].resolve())
    assert settings["map_sha256"] == digest(files[1])
    assert policy.position_uncertainty_m >= .2
    assert "forecast_step_s" not in settings["policy"]


@pytest.mark.parametrize("change", [dict(map_id="old_map"), dict(map_sha256="old_hash"),
    dict(alignment_sha256="old_hash"), dict(source_url="https://lab"), dict(schema="old")])
def test_mismatched_identity_or_endpoint_rejected(files, change):
    files[3].update(change)
    write_settings(files)
    with pytest.raises(ValueError):
        load(files)


def test_map_changed_after_configuration_is_bound(files):
    files[1].write_text("<osm version='0.6'><node id='1'/></osm>")
    with pytest.raises(ValueError, match="map hash"):
        load(files)


@pytest.mark.parametrize("change", [dict(physical_validation="not_performed"),
    dict(map_name="other"), dict(source_frame=""), dict(x=float("nan")),
    dict(rmse_m=-1), dict(max_error_m=.01), dict(target_frame="odom")])
def test_alignment_content_validated_even_with_matching_hash(files, change):
    alignment = json.loads(files[2].read_text())
    alignment.update(change)
    files[2].write_text(json.dumps(alignment))
    files[3]["alignment_sha256"] = digest(files[2])
    write_settings(files)
    with pytest.raises(ValueError):
        load(files)


def test_position_bound_must_include_alignment_error(files):
    files[3]["policy"]["position_uncertainty_m"] = .1
    write_settings(files)
    with pytest.raises(ValueError, match="alignment maximum error"):
        load(files)


@pytest.mark.parametrize("change", [dict(max_age_s=0), dict(max_age_s=True),
    dict(max_age_s=float("nan")), dict(minimum_points=False), dict(padding_m=-1),
    dict(association_radius_m=0), dict(min_z_m=3.)])
def test_cloud_settings_fail_before_node_or_motion_start(files, change):
    files[3]["cloud"].update(change)
    write_settings(files)
    with pytest.raises(ValueError):
        load(files)


def test_missing_cloud_and_unknown_policy_settings_rejected(files):
    del files[3]["cloud"]["padding_m"]
    write_settings(files)
    with pytest.raises(ValueError, match="explicitly specify"):
        load(files)


@pytest.fixture
def node_class(monkeypatch):
    """Only message/ROS plumbing is faked; tests execute the real tick/policy."""
    modules = {
        "rclpy": NS(), "rclpy.node": NS(Node=object),
        "rclpy.qos": NS(DurabilityPolicy=NS(TRANSIENT_LOCAL=1), QoSProfile=object,
                         qos_profile_sensor_data=object()),
        "nav_msgs.msg": NS(Odometry=object, Path=object), "agilex_msgs.msg": NS(Trajectory=object, TrailerState=object), "sensor_msgs.msg": NS(PointCloud2=object),
        "std_msgs.msg": NS(Float64MultiArray=lambda **kw: NS(**kw), String=lambda **kw: NS(**kw)),
        "std_srvs.srv": NS(Trigger=object), "geometry_msgs.msg": NS(PoseStamped=object),
        "truck_hybrid_astar.msg": NS(Trajectory=object),
        "tf2_ros": NS(Buffer=object, TransformListener=object),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return create_node_class()


def bare_node(files, node_class):
    settings, config = load(files)
    node = object.__new__(node_class)
    node.settings = settings
    node.trailer = False
    node.runtime = PedestrianRuntime(config, TruckBody(1.1, .74, .15))
    node.runtime.set_route((RoutePoint(0., 0., 0., .3, 1), RoutePoint(3., 0., 0., .3, 1)))
    node.odom, node.odom_at = (0., 0., 0., 0.), 100.
    node.inhibit, node.inhibit_at = False, 100.
    node.cloud, node.cloud_at, node.cloud_stamp_s = (), -float("inf"), -float("inf")
    node.cloud_reason = "no_cloud"
    node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=100_000_000_000))
    node.published = {}
    for name in ("decision", "observation", "planner"):
        node.published[name] = []
        setattr(node, name+"_pub", NS(publish=node.published[name].append))
    return node


def test_fresh_empty_source_tick_allows_route_without_manual_clearance(files, node_class, monkeypatch):
    monkeypatch.setattr("agilex_bringup.pedestrian_node.time.monotonic", lambda: 100.)
    node = bare_node(files, node_class)
    node.source = NS(snapshot=lambda now: PedestrianSnapshot(available=True, xy=()), diagnostics=lambda now: {})
    node.tick()
    report = json.loads(node.published["decision"][-1].data)
    assert report['source_fresh'] and not report['stop_requested']
    assert report['speed_limit_mps'] == .3 and not report['operator_release_required']
    assert node.published['planner'][-1].data[1] == 0.


def test_only_sensor_person_class_creates_runtime_boxes_and_motion_hold(files, node_class, monkeypatch):
    from test_human_presence import batch, sender

    node = bare_node(files, node_class)
    # Source (0, 0) maps to (2, 3), directly inside the current truck body.
    node.odom = (2., 3., 0., 0.)
    node.runtime.set_route((RoutePoint(2., 3., 0., .3, 1), RoutePoint(5., 3., 0., .3, 1)))
    state = sender.DetectionState('ground_aligned_3')
    decoder = PedestrianDecoder(files[2], 'generated/current')
    for now, label, stop in ((100., 0, False), (100.1, 6, True),
                             (100.2, 1, True), (101.1, 1, False)):
        monkeypatch.setattr('agilex_bringup.pedestrian_node.time.monotonic', lambda: now)
        node.odom_at = node.inhibit_at = now
        message = batch(stamp=now-90., people=((0., 0.),))
        message.feature_objects[0].object.semantic.type = label
        assert state.observe(message, now-90.+.01, received_at=now)
        snapshot = decoder.decode(json.dumps(state.snapshot('nonce', now)).encode(), 'nonce', now, now)
        assert snapshot.fresh
        node.source = NS(snapshot=lambda timestamp: snapshot, diagnostics=lambda now: {})
        node.tick()
        report = json.loads(node.published['decision'][-1].data)
        assert report['source_fresh'] and report['stop_requested'] is stop
        assert bool(report['retained_boxes']) is (label == 6)
        assert len(node.published['planner'][-1].data) == (67 if label == 6 else 3)
        assert bool(report['retained_circles']) is (label == 6)
        assert not report['operator_release_required']


def test_missing_source_tick_holds_and_immediately_invalidates_planner(files, node_class, monkeypatch):
    monkeypatch.setattr("agilex_bringup.pedestrian_node.time.monotonic", lambda: 100.)
    node = bare_node(files, node_class)
    node.source = NS(snapshot=lambda now: PedestrianSnapshot(reason="disconnected"), diagnostics=lambda now: {})
    node.tick()
    report = json.loads(node.published["decision"][-1].data)
    assert report["stop_requested"] and report["speed_limit_mps"] == 0.
    assert not report["source_fresh"] and not report['operator_release_required']
    assert node.published["planner"][-1].data == [0.]


def test_tick_exception_never_publishes_a_valid_empty_overlay(files, node_class, monkeypatch):
    monkeypatch.setattr("agilex_bringup.pedestrian_node.time.monotonic", lambda: 100.)
    node = bare_node(files, node_class)

    def fail(now):
        raise ValueError("malformed observation")

    node.current = fail
    node.tick()
    report = json.loads(node.published["decision"][-1].data)
    assert report["stop_requested"] and report["reason"].startswith("supervisor_error:")
    assert node.published["planner"][-1].data == [0.]


def test_person_circle_stays_small_with_clouds_and_legacy_padding(files, node_class):
    node = bare_node(files, node_class)
    node.source = NS(snapshot=lambda now: PedestrianSnapshot(available=True, xy=((1., 2.),)))
    node.cloud = ((1.75, 2., 1.),)*8
    node.cloud_at, node.cloud_stamp_s = 100., 100.
    _, fresh, boxes = node.current(100.)
    assert fresh and boxes[0].radius_m == .3
    assert boxes[0].bounds.xmax == pytest.approx(1.3)
    original = boxes
    node.cloud_at = 99.
    _, fresh, boxes = node.current(100.)
    assert fresh and boxes == original
    assert node.cloud_reason == 'fixed_person_circle_no_cloud_inflation'


def test_saved_profile_without_radius_uses_compact_circle(files):
    del files[3]['policy']['person_radius_m']
    write_settings(files)
    _, policy = load(files)
    assert policy.person_radius_m == .3


@pytest.mark.parametrize('radius', [0, -1, True, float('nan'), float('inf')])
def test_invalid_final_person_radius_is_rejected(files, radius):
    files[3]['policy']['person_radius_m'] = radius
    write_settings(files)
    with pytest.raises(ValueError):
        load(files)


def test_requested_circle_area_is_under_one_quarter_of_previous_robot_box():
    draft = json.loads(TEMPLATE.with_name('pedestrian.robot-draft.json').read_text())['policy']
    previous_radius = (draft['fallback_radius_m']+draft['position_uncertainty_m']
                       +draft['person_speed_bound_mps']*draft['acquisition_age_bound_s'])
    assert draft['person_radius_m'] == .3
    assert 3.141592653589793*draft['person_radius_m']**2 < (2*previous_radius)**2/4


def test_app_binds_current_map_alignment_and_endpoint_without_environment(files, tmp_path):
    from agilex_app.pedestrian_configuration import bind_configuration
    configuration, map_file, alignment, settings = files
    settings.update(map_id="old map", map_sha256="old", alignment_sha256="old", source_url="http://old")
    path = bind_configuration(settings, map_id="generated/current", map_file=map_file,
                              alignment_path=alignment, source_url="current-lab:8765", mode="simulation",
                              directory=tmp_path / "profiles")
    data, _ = load_runtime_config(path, map_id="generated/current", map_file=map_file)
    assert data["source_url"] == "http://current-lab:8765/human-presence"
    assert data["alignment_path"] == str(alignment.resolve())
    assert data["policy"] == settings["policy"] and data["cloud"] == settings["cloud"]


def test_app_cannot_bless_candidate_or_convert_simulation_assumptions(files, tmp_path):
    from agilex_app.pedestrian_configuration import bind_configuration
    _, map_file, alignment, settings = files
    args = dict(map_id="generated/current", map_file=map_file, alignment_path=alignment,
                source_url="lab:8765", directory=tmp_path / "profiles")
    with pytest.raises(ValueError, match="robot_experiment"):
        bind_configuration(settings, mode="robot", **args)
    candidate = json.loads(alignment.read_text())
    candidate["physical_validation"] = "not_performed"
    alignment.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="physical_validation"):
        bind_configuration(settings, mode="simulation", **args)
    assert not list((tmp_path / "profiles").glob("*.json"))


def test_robot_draft_preserves_assumptions_and_enforces_alignment_bound(files, tmp_path):
    from agilex_app.pedestrian_configuration import bind_configuration

    draft = json.loads(TEMPLATE.with_name('pedestrian.robot-draft.json').read_text())
    _, map_file, alignment, _ = files
    args = dict(map_id='generated/current', map_file=map_file, alignment_path=alignment,
                source_url='lab:8765', mode='robot', directory=tmp_path / 'profiles')
    # User's 10 cm estimate cannot override an alignment that declares 20 cm.
    with pytest.raises(ValueError, match='alignment maximum error'):
        bind_configuration(draft, **args)
    registration = json.loads(alignment.read_text())
    registration.update(rmse_m=.04, max_error_m=.08, physical_validation='not_performed')
    alignment.write_text(json.dumps(registration))
    with pytest.raises(ValueError, match='physical_validation'):
        bind_configuration(draft, **args)
    # Synthetic qualified registration allows binding; assumption provenance
    # remains in the runtime configuration and thus in its recorded evidence.
    registration['physical_validation'] = 'verified'
    alignment.write_text(json.dumps(registration))
    path = bind_configuration(draft, **args)
    data, _ = load_runtime_config(path, map_id='generated/current', map_file=map_file)
    assert data['assumptions'] == draft['assumptions']
    assert data['policy'] == draft['policy']
