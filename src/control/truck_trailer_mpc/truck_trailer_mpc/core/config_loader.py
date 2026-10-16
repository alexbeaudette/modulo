"""YAML configuration loading for the truck-trailer MPC controller."""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - exercised on minimal installs
    yaml = None

from .config import TruckTrailerMpcConfig, Geometry


def load_controller_config(path: str | Path | None = None) -> TruckTrailerMpcConfig:
    """Load a controller config from YAML with optional include files."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "core" / "default.yaml"
        if not path.is_file():
            from ament_index_python.packages import get_package_share_directory
            path = Path(get_package_share_directory("truck_trailer_mpc")) / "controller_config" / "default.yaml"
    if yaml is None:
        raise RuntimeError("PyYAML is required to load TruckTrailerMPC YAML configs.")
    data = _load_yaml_with_includes(Path(path))
    return _config_from_dict(data)


def _load_yaml_with_includes(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    includes = data.pop("include", [])
    if isinstance(includes, str):
        includes = [includes]
    merged: dict = {}
    for include in includes:
        merged.update(_load_yaml_with_includes(path.parent / include))
    merged.update(data)
    return merged


def _config_from_dict(data: dict) -> TruckTrailerMpcConfig:
    valid = {field.name for field in fields(TruckTrailerMpcConfig)}
    unknown = sorted(set(data) - valid)
    if unknown:
        raise ValueError(f"Unknown TruckTrailerMpcConfig fields: {unknown}")
    geom_data = data.get("geom")
    if isinstance(geom_data, dict):
        data = dict(data)
        data["geom"] = _dataclass_from_dict(Geometry(), geom_data)
    return _dataclass_from_dict(TruckTrailerMpcConfig(), data)


def _dataclass_from_dict(defaults, data: dict):
    if not is_dataclass(defaults):
        raise TypeError("defaults must be a dataclass instance")
    valid = {field.name for field in fields(defaults)}
    unknown = sorted(set(data) - valid)
    if unknown:
        raise ValueError(f"Unknown {type(defaults).__name__} fields: {unknown}")
    return replace(defaults, **data)
