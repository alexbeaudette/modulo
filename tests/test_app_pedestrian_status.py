"""Supervisor display bridge checks without ROS/Qt; no command publication."""
import json
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pedestrian_app_bridge', ROOT / 'src/gui/agilex_app/agilex_app/ros.py')
bridge_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge_module)
Latest, RosBridge, parse_pedestrian_decision = bridge_module.Latest, bridge_module.RosBridge, bridge_module.parse_pedestrian_decision


def decision(**overrides):
    data = dict(schema='agilex.pedestrian_decision.v1', enabled=True, state="HOLD", stop_requested=True, operator_release_required=True,
                source_fresh=True, reason="person_on_route", speed_limit_mps=0.,
                replan_state="idle", source_reason="fresh_xy", map_id="generated/lab", trailer=False)
    data.update(overrides)
    return data


@pytest.mark.parametrize("overrides", [dict(enabled=1), dict(source_fresh=None),
    dict(operator_release_required="true"), dict(speed_limit_mps=float("nan")),
    dict(speed_limit_mps=-1), dict(state=""), dict(reason=None), dict(replan_state=[]),
    dict(map_id=[]), dict(trailer=1), dict(schema='other')])
def test_malformed_runtime_status_is_rejected(overrides):
    with pytest.raises(ValueError):
        parse_pedestrian_decision(json.dumps(decision(**overrides)))


@pytest.mark.parametrize('boxes', [None, {}, [dict(xmin=0., ymin=0., xmax=0., ymax=1.)],
    [dict(xmin=0., ymin=0., xmax=float('nan'), ymax=1.)], [dict(xmin=True, ymin=0., xmax=1., ymax=1.)], [{}]])
def test_malformed_collision_boxes_are_rejected(boxes):
    with pytest.raises(ValueError):
        parse_pedestrian_decision(json.dumps(decision(retained_boxes=boxes)))


@pytest.mark.parametrize('circles', [None, {}, [{}], [dict(x=0., y=0., radius_m=0.)],
    [dict(x=float('nan'), y=0., radius_m=.2)], [dict(x=0., y=True, radius_m=.2)]])
def test_malformed_person_circles_are_rejected(circles):
    with pytest.raises(ValueError):
        parse_pedestrian_decision(json.dumps(decision(retained_circles=circles)))


def bridge():
    b = object.__new__(RosBridge)
    b.pedestrian_decision, b.pedestrian_reply = Latest(), None
    return b


def test_runtime_callback_and_invalid_message_remove_release_permission():
    b = bridge()
    b._pedestrian_decision(NS(data=json.dumps(decision())))
    assert b.pedestrian_decision.fresh(.3)
    assert b.pedestrian_decision.value["operator_release_required"]
    b._pedestrian_decision(NS(data="not-json"))
    assert not b.pedestrian_decision.fresh(.3)
    b.pedestrian_action()
    assert b.pedestrian_reply == (False, "Pedestrian supervisor is unavailable.")


def test_release_requires_fresh_explicit_operator_request():
    b = bridge()
    for data, expired in [(decision(enabled=False), False), (decision(), True),
                          (decision(stop_requested=False), False),
                          (decision(operator_release_required=False), False)]:
        b.pedestrian_decision.set(data)
        if expired:
            b.pedestrian_decision.at -= 1.
        b.pedestrian_action()
        assert not b.pedestrian_reply[0]


def test_release_calls_only_trigger_and_preserves_status(monkeypatch):
    monkeypatch.setitem(sys.modules, "std_srvs.srv", NS(Trigger=NS(Request=object)))
    b = bridge()
    data = decision()
    b.pedestrian_decision.set(data)
    calls = []

    def call(request):
        calls.append(request)
        return NS(add_done_callback=lambda callback: callback(NS(
            result=lambda: NS(success=False, message="Person still present"))))

    b._pedestrian_release_client = NS(service_is_ready=lambda: True, call_async=call)
    b.pedestrian_action()
    assert len(calls) == 1
    assert b.pedestrian_reply == (False, "Person still present")
    assert b.pedestrian_decision.value is data
