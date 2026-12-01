"""Create explicit runtime settings from the app's current display bindings."""
import hashlib
import json
from pathlib import Path

from agilex_bringup.pedestrian_node import load_runtime_config
from agilex_bringup.pedestrian_source import endpoint_url


def bind_configuration(settings, *, map_id, map_file, alignment_path, source_url, mode, directory):
    """Write a content-addressed profile, preserving the operator's policy bounds.

    Reuse runtime validation; never bless a candidate alignment, lower uncertainty
    or convert a simulation profile into robot assumptions automatically.
    """
    if not isinstance(settings, dict):
        raise ValueError("Expected pedestrian experiment settings as a JSON object")
    deployment = "simulation" if mode == "simulation" else "robot_experiment"
    if settings.get("deployment") != deployment:
        raise ValueError(f"Load settings for deployment {deployment}")
    alignment = Path(alignment_path).resolve()
    data = dict(settings, schema="agilex.pedestrian_runtime.v1", map_id=map_id,
                map_sha256=hashlib.sha256(Path(map_file).read_bytes()).hexdigest(),
                alignment_path=str(alignment),
                alignment_sha256=hashlib.sha256(alignment.read_bytes()).hexdigest(),
                source_url=endpoint_url(source_url))
    raw = json.dumps(data, indent=2, allow_nan=False)+"\n"
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (hashlib.sha256(raw.encode()).hexdigest()+".json")
    path.write_text(raw, encoding="utf-8")
    try:
        load_runtime_config(path, map_id=map_id, map_file=map_file)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return str(path.resolve())
