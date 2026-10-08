"""Opt-in V5 seed observations, with post-run serialization and strict integrity.

``emit`` only appends references to immutable planner inputs and copied seed
vectors supplied by callers. It performs no map copying, hashing, crop creation
or disk I/O. Call ``write`` outside the planner deadline. Generated/unattempted
seeds are censored observations, never negative training labels. Attempt labels
and the authoritative final mission outcome remain separate events.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

from planner_core.common import GridMap, OccupancyGridCollisionChecker

SCHEMA = "v5_direct_seed_capture/v1"
CROP_SPEC = {"reference_point": "trailer_rear_axle", "frame": "x_forward_y_left",
             "width_m": 40.0, "height_m": 40.0, "resolution_m": 0.25,
             "shape": [3, 160, 160], "channels": ["hard_occupancy", "known", "out_of_map"],
             "implementation": "planner_core.v4.learning_data.extract_v4_learning_features",
             "creation": "postprocess_only_not_during_timed_planning"}
EVENT_ROLES = {
    "mission_context": "context", "opportunity": "context", "problem": "context",
    "seed_generated": "pre_attempt", "prescreen": "pre_attempt", "attempt_started": "pre_attempt",
    "attempt_finished": "post_attempt", "direct_outcome": "post_direct",
    "mission_outcome": "post_mission", "direct_skipped": "post_direct",
    "stage_maps": "context", "phase_schedule": "pre_attempt", "generation_context": "pre_attempt",
}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _qualified(cls):
    return f"{cls.__module__}.{cls.__name__}"


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


class _Snapshot:
    def __init__(self):
        self.maps = {}
        self.grid_ids = {}

    def __call__(self, value):
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, np.generic):
            return self(value.item())
        if isinstance(value, float):
            if math.isfinite(value):
                return value
            return {"value": None, "status": "nan" if math.isnan(value) else
                    ("positive_infinity" if value > 0 else "negative_infinity")}
        if isinstance(value, OccupancyGridCollisionChecker):
            return {"__type__": "OccupancyGridCollisionChecker", "grid": self(value.grid),
                    "config": self(value.config), "use_broad_phase": value.use_broad_phase}
        if isinstance(value, GridMap):
            identity = id(value)
            if identity not in self.grid_ids:
                key = f"grid_{len(self.maps):04d}"
                self.grid_ids[identity] = key
                self.maps[key] = np.asarray(value.data, dtype=np.int64).reshape(value.height, value.width)
            return {"__type__": "GridMap", "data_npz_key": self.grid_ids[identity],
                    **{field.name: self(getattr(value, field.name)) for field in fields(value) if field.name != "data"}}
        if is_dataclass(value) and not isinstance(value, type):
            return {"__type__": _qualified(type(value)),
                    **{field.name: self(getattr(value, field.name)) for field in fields(value) if field.init}}
        if isinstance(value, np.ndarray):
            return self(value.tolist())
        if isinstance(value, (tuple, list)):
            return [self(item) for item in value]
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError("snapshot mappings require string keys")
            return {key: self(item) for key, item in value.items()}
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"unsupported capture value: {type(value).__name__}")


def _indices(events):
    opportunities = {}
    contexts, outcomes = [], []
    for event in events:
        name, payload, sequence = event["event"], event["payload"], event["sequence"]
        if name == "mission_context":
            contexts.append(sequence)
        if name == "mission_outcome":
            outcomes.append(sequence)
        opportunity_id = payload.get("opportunity_id")
        if opportunity_id is None:
            if name not in {"mission_context", "mission_outcome", "direct_skipped", "stage_maps"}:
                raise ValueError(f"{name} requires opportunity_id")
            continue
        if not isinstance(opportunity_id, str) or not opportunity_id:
            raise ValueError("invalid opportunity_id")
        if name == "opportunity":
            if opportunity_id in opportunities:
                raise ValueError("duplicate opportunity_id")
            opportunities[opportunity_id] = {"context_sequence": sequence, "event_sequences": [], "problems": {}, "seeds": {}}
        if opportunity_id not in opportunities:
            raise ValueError("event precedes its opportunity")
        opportunity = opportunities[opportunity_id]
        opportunity["event_sequences"].append(sequence)
        if name == "problem":
            problem_id = payload.get("problem_id")
            if not isinstance(problem_id, str) or not problem_id or problem_id in opportunity["problems"]:
                raise ValueError("invalid or duplicate problem_id")
            opportunity["problems"][problem_id] = sequence
        if name == "phase_schedule":
            scheduled = payload.get("candidate_ids")
            if (not isinstance(scheduled, list) or len(scheduled) != len(set(scheduled))
                    or any(candidate not in opportunity["seeds"] for candidate in scheduled)):
                raise ValueError("invalid phase schedule candidate references")
        if name == "generation_context" and payload.get("problem_id") not in opportunity["problems"]:
            raise ValueError("generation context references unknown problem")
        candidate_id = payload.get("candidate_id")
        if name in {"seed_generated", "prescreen", "attempt_started", "attempt_finished"}:
            if not isinstance(candidate_id, str) or not candidate_id:
                raise ValueError("candidate event requires candidate_id")
            if name == "seed_generated":
                if candidate_id in opportunity["seeds"]:
                    raise ValueError("duplicate candidate_id")
                if payload.get("problem_id") not in opportunity["problems"]:
                    raise ValueError("seed references unknown problem")
                vector = payload.get("vector")
                if not isinstance(vector, list) or not vector or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vector
                ):
                    raise ValueError("seed vector must contain finite numbers")
                opportunity["seeds"][candidate_id] = {"event_sequences": [], "status": "generated_unattempted"}
            if candidate_id not in opportunity["seeds"]:
                raise ValueError("event references unknown seed")
            seed = opportunity["seeds"][candidate_id]
            seed["event_sequences"].append(sequence)
            if name == "attempt_started":
                if seed["status"] != "generated_unattempted":
                    raise ValueError("duplicate attempt start")
                seed["status"] = "attempt_incomplete"
            if name == "attempt_finished":
                if seed["status"] != "attempt_incomplete":
                    raise ValueError("attempt outcome has no matching start")
                seed["status"] = "attempted"
        if name == "direct_outcome":
            selected = payload.get("selected_candidate_id")
            if selected is not None and selected not in opportunity["seeds"]:
                raise ValueError("selected candidate does not exist")
    if len(contexts) != 1 or len(outcomes) != 1 or contexts[0] != 0 or outcomes[0] != len(events) - 1:
        raise ValueError("capture requires one initial mission_context and one final mission_outcome")
    return {"mission_context_sequence": contexts[0], "mission_outcome_sequence": outcomes[0], "opportunities": opportunities}


class V5LearningRecorder:
    """Single-mission opt-in recorder; all payload references must stay immutable."""

    def __init__(self, mission_id, provenance=None):
        if not isinstance(mission_id, str) or not mission_id:
            raise ValueError("mission_id must be a nonempty string")
        self.mission_id = mission_id
        self.provenance = {} if provenance is None else dict(provenance)
        self.events = []

    def emit(self, event, **payload):
        if event not in EVENT_ROLES:
            raise ValueError(f"unknown V5 learning event: {event}")
        self.events.append({"sequence": len(self.events), "event": event,
                            "data_role": EVENT_ROLES[event], "payload": payload})

    def write(self, directory):
        """Serialize after planning; refuse existing destinations and partial captures."""
        directory = Path(directory)
        if directory.exists():
            raise FileExistsError(directory)
        _check_provenance(self.provenance)
        snapshot = _Snapshot()
        events = snapshot(self.events)
        metadata = {"schema": SCHEMA, "mission_id": self.mission_id, "events": events,
                    "indices": _indices(events), "crop_spec": CROP_SPEC,
                    "provenance": snapshot(self.provenance),
                    "environment": {"python": sys.version, "platform": platform.platform(),
                                    "numpy": np.__version__, "interpreter": sys.executable,
                                    "capture_source_sha256": _sha(__file__)},
                    "target_semantics": "seed_attempt_outcomes_separate_from_final_mission; unattempted_is_censored"}
        directory.mkdir(parents=True)
        _write_json(directory / "metadata.json", metadata)
        np.savez_compressed(directory / "maps.npz", **snapshot.maps)
        _write_json(directory / "manifest.json", {"schema": SCHEMA, "mission_id": self.mission_id,
                    "files": {name: _sha(directory / name) for name in ("metadata.json", "maps.npz")}})
        validate_capture(directory)
        return directory


def _read_json(path):
    def invalid(value):
        raise ValueError(f"nonfinite JSON token: {value}")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=invalid, object_pairs_hook=pairs)


def _check_provenance(provenance):
    if (not isinstance(provenance, dict) or provenance.get("split") not in {"train", "validation", "test"}
            or not isinstance(provenance.get("split_group"), str) or not provenance["split_group"]):
        raise ValueError("capture provenance requires split train/validation/test and nonempty split_group")


def load_capture(directory):
    """Return checked metadata and raw map arrays (no executable deserialization)."""
    directory = Path(directory)
    manifest = _read_json(directory / "manifest.json")
    if manifest.get("schema") != SCHEMA or set(manifest.get("files", {})) != {"metadata.json", "maps.npz"}:
        raise ValueError("invalid capture manifest/schema")
    for name, digest in manifest["files"].items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or _sha(path) != digest:
            raise ValueError(f"capture checksum mismatch: {name}")
    metadata = _read_json(directory / "metadata.json")
    if metadata.get("schema") != SCHEMA or metadata.get("mission_id") != manifest.get("mission_id"):
        raise ValueError("capture metadata identity mismatch")
    if metadata.get("crop_spec") != CROP_SPEC or not isinstance(metadata.get("provenance"), dict):
        raise ValueError("invalid capture context metadata")
    _check_provenance(metadata["provenance"])
    with np.load(directory / "maps.npz", allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("duplicate map archive keys")
        maps = {key: archive[key] for key in archive.files}
    references = set()
    def check(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("nonfinite JSON number")
        if isinstance(value, list):
            for item in value:
                check(item)
        if not isinstance(value, dict):
            return
        if value.get("__type__") == "GridMap":
            key = value.get("data_npz_key")
            if key not in maps:
                raise ValueError("missing map array")
            array = maps[key]
            if array.dtype.kind not in "iu" or array.shape != (value.get("height"), value.get("width")):
                raise ValueError("invalid map shape or dtype")
            if not isinstance(value.get("resolution"), (int, float)) or value["resolution"] <= 0:
                raise ValueError("invalid map resolution")
            for name in ("origin_x", "origin_y", "origin_yaw", "resolution"):
                if not isinstance(value.get(name), (int, float)) or not math.isfinite(value[name]):
                    raise ValueError("nonfinite map geometry")
            references.add(key)
        for item in value.values():
            check(item)
    check(metadata)
    if references != set(maps):
        raise ValueError("unreferenced map arrays")
    events = metadata.get("events")
    if not isinstance(events, list):
        raise ValueError("events must be a list")
    for sequence, event in enumerate(events):
        if (not isinstance(event, dict) or event.get("sequence") != sequence
                or event.get("event") not in EVENT_ROLES
                or event.get("data_role") != EVENT_ROLES[event["event"]]
                or not isinstance(event.get("payload"), dict)):
            raise ValueError("invalid event schema or sequence")
    if metadata.get("indices") != _indices(events):
        raise ValueError("capture event index mismatch")
    return metadata, maps


def validate_capture(directory):
    metadata, maps = load_capture(directory)
    return {"valid": True, "schema": SCHEMA, "mission_id": metadata["mission_id"],
            "events": len(metadata["events"]), "maps": len(maps),
            "opportunities": len(metadata["indices"]["opportunities"])}


def export_capture_features(directory, destination):
    """Postprocess checked opportunities through the shared feature extractor.

    Unknown switch history stays unknown: those records retain full raw inputs
    and map crops, but do not receive the old action model's scalar features.
    No action label is invented for these seed-level observations.
    """
    from planner_core.learning.contract import validate_crops
    from planner_core.v4.learning_data import extract_local_map_features, extract_v4_learning_features
    directory, destination = Path(directory), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    metadata, maps = load_capture(directory)
    crops, records = [], []
    for opportunity_id, index in metadata["indices"]["opportunities"].items():
        raw = metadata["events"][index["context_sequence"]]["payload"]
        # Restore only replay inputs: other context fields remain typed metadata.
        context = {name: restore_snapshot(raw[name], maps) for name in ("start", "goal", "checker")}
        checker = context["checker"]
        if not math.isclose(checker.grid.resolution, CROP_SPEC["resolution_m"], abs_tol=1e-12, rel_tol=0):
            raise ValueError("capture crop export requires native 0.25 m resolution; resampling is not implicit")
        distance = raw.get("initial_distance_since_switch")
        scalar_features = None
        kwargs = dict(goal=context["goal"], collision_checker=checker, map_id=metadata["mission_id"],
                      map_sha256=_sha(directory / "maps.npz"))
        if distance is not None:
            features = extract_v4_learning_features(context["start"], steering=raw["start_steering"],
                        direction=raw["start_direction"], distance_since_switch=distance, **kwargs)
            local_map, scalar_features = features.local_map, features.scalar_features
        else:
            local_map = extract_local_map_features(context["start"], **kwargs)
        crops.append(np.asarray([local_map.hard_occupancy, local_map.known, local_map.out_of_map], dtype=np.uint8))
        records.append({"opportunity_id": opportunity_id, "context_event_sequence": index["context_sequence"],
                        "split": metadata["provenance"]["split"], "split_group": metadata["provenance"]["split_group"],
                        "scalar_features": scalar_features, "raw_inputs": raw,
                        "switch_history_status": "unknown" if distance is None else "known",
                        "target_semantics": "seed_labels_in_capture_attempt_events_not_ordinary_actions"})
    tensor = np.asarray(crops, dtype=np.uint8) if crops else np.empty((0, 3, 160, 160), dtype=np.uint8)
    validate_crops(tensor)
    destination.mkdir(parents=True)
    _write_json(destination / "records.json", records)
    np.savez_compressed(destination / "map_features.npz", crops=tensor)
    _write_json(destination / "manifest.json", {"schema": "v5_seed_features/v1", "crop_spec": CROP_SPEC,
                "record_count": len(records), "source": str(directory.resolve()),
                "source_manifest_sha256": _sha(directory / "manifest.json"),
                "files": {name: _sha(destination / name) for name in ("records.json", "map_features.npz")}})
    return len(records)


def restore_snapshot(value, maps):
    """Restore allowlisted replay inputs; never import artifact-specified modules."""
    if isinstance(value, list):
        return tuple(restore_snapshot(item, maps) for item in value)
    if not isinstance(value, dict):
        return value
    if set(value) == {"value", "status"} and value["value"] is None:
        statuses = {"positive_infinity": math.inf, "negative_infinity": -math.inf, "nan": math.nan}
        if value["status"] not in statuses:
            raise ValueError("unknown nonfinite status")
        return statuses[value["status"]]
    kind = value.get("__type__")
    if kind == "GridMap":
        return GridMap(**{name: item for name, item in value.items() if name not in {"__type__", "data_npz_key"}},
                       data=tuple(int(item) for item in maps[value["data_npz_key"]].ravel()))
    if kind == "OccupancyGridCollisionChecker":
        return OccupancyGridCollisionChecker(restore_snapshot(value["grid"], maps),
                                              restore_snapshot(value["config"], maps),
                                              use_broad_phase=value["use_broad_phase"])
    if kind:
        from planner_core import common
        from planner_core.articulated_state_space import ArticulatedStateSpaceParameters
        from planner_core.cpp_hybrid_astar_v4.goals import FlexibleParkingGoalRegion
        from planner_core.v4.mission import DirectedParkingGoalRegion
        from planner_core.v4.planner import V4ReplayParameters
        from . import config
        from .circulation import CirculationMap, ParkingSpace
        from .goal_out_shooting import SolveOutcome
        classes = [getattr(common, name) for name in ("PlannerState", "PlannerGeometry", "CollisionConfig", "ParkingGoalRegion")]
        classes += [ArticulatedStateSpaceParameters, FlexibleParkingGoalRegion, DirectedParkingGoalRegion, V4ReplayParameters]
        classes += [CirculationMap, ParkingSpace, SolveOutcome]
        classes += [getattr(config, name) for name in config.__all__ if name.startswith("V5") and isinstance(getattr(config, name), type)]
        allowed = {_qualified(cls): cls for cls in classes}
        if kind not in allowed:
            raise ValueError(f"snapshot type not allowed for restoration: {kind}")
        kwargs = {key: restore_snapshot(item, maps) for key, item in value.items() if key != "__type__"}
        if allowed[kind] is SolveOutcome:
            kwargs["parameters"] = np.asarray(kwargs["parameters"], dtype=np.float64)
        return allowed[kind](**kwargs)
    return {key: restore_snapshot(item, maps) for key, item in value.items()}
