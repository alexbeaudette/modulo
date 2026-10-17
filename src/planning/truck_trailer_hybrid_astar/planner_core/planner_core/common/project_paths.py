"""Resolve project-owned resources in source and installed layouts."""

from __future__ import annotations

import os
import sysconfig
from pathlib import Path


_ROOT_ENV = "TRUCK_TRAILER_PROJECT_ROOT"


def project_root() -> Path:
    """Return the source root or installed planner-core share directory.

    ``TRUCK_TRAILER_PROJECT_ROOT`` is an explicit override for controlled runs.
    It must name a directory containing the project resource layout.
    """

    override = os.environ.get(_ROOT_ENV)
    if override:
        root = Path(override).expanduser().resolve()
        if _looks_like_resource_root(root):
            return root
        raise RuntimeError(f"{_ROOT_ENV} does not identify project resources: {root}")

    for candidate in Path(__file__).resolve().parents:
        if _looks_like_source_root(candidate):
            return candidate

    installed = Path(sysconfig.get_path("data")) / "share" / "planner_core"
    if _looks_like_resource_root(installed):
        return installed

    raise RuntimeError(
        "unable to locate truck-trailer project resources; install planner_core "
        f"with its data files or set {_ROOT_ENV}"
    )


def asset_path(*parts: str) -> Path:
    """Return an authoritative project asset path."""

    return project_root().joinpath("assets", *parts)


def config_path(*parts: str) -> Path:
    """Return an authoritative project configuration path."""

    return project_root().joinpath("configs", *parts)


def package_share_path(package_name: str, *parts: str, root: Path | None = None) -> Path:
    """Resolve a package-owned file without requiring ROS Python imports."""

    source_root = root or project_root()
    source = source_root.joinpath("src", package_name, *parts)
    if source.exists():
        return source

    installed = Path(sysconfig.get_path("data")).joinpath("share", package_name, *parts)
    if installed.exists():
        return installed

    raise RuntimeError(f"unable to locate {package_name} resource: {'/'.join(parts)}")


def _looks_like_source_root(path: Path) -> bool:
    return (path / "AGENTS.md").is_file() and (path / "src" / "planner_core").is_dir()


def _looks_like_resource_root(path: Path) -> bool:
    return (path / "assets" / "maps").is_dir() and (path / "configs").is_dir()


__all__ = ["asset_path", "config_path", "package_share_path", "project_root"]
