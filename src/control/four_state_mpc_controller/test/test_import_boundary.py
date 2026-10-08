"""Tests that the Autoware adapter depends only on the public controller API."""

import ast
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PACKAGE = PACKAGE_ROOT / "four_state_mpc_controller"
ALLOWED_PUBLIC_IMPORTS = {
    "PathReference",
    "FourStateMpcController",
    "load_controller_config",
}
FORBIDDEN_TOP_LEVEL_MODULES = {
    "examples",
    "tests",
    "validation",
}
FORBIDDEN_CONTROLLER_INTERNALS = {
    "config",
    "config_loader",
    "geometry",
    "math_utils",
    "models",
    "path_reference",
    "qp_solver",
    "reference_builder",
    "four_state_mpc",
}


def runtime_python_files() -> list[Path]:
    return sorted(path for path in RUNTIME_PACKAGE.glob("*.py") if path.name != "__init__.py")


def parse_runtime_file(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def iter_imports():
    for path in runtime_python_files():
        tree = parse_runtime_file(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    yield path, alias.name, None
            elif isinstance(node, ast.ImportFrom):
                names = tuple(alias.name for alias in node.names)
                yield path, node.module or "", names


def test_adapter_uses_only_public_four_state_mpc_imports():
    violations = []
    for path, module, imported_names in iter_imports():
        if module == "four_state_mpc" and imported_names is None:
            violations.append(f"{path.name}: imports four_state_mpc package directly")
        elif module == "four_state_mpc":
            unexpected = set(imported_names or ()) - ALLOWED_PUBLIC_IMPORTS
            if unexpected:
                violations.append(f"{path.name}: unexpected public imports {sorted(unexpected)}")
        elif module.startswith("four_state_mpc."):
            violations.append(f"{path.name}: imports controller internal module {module}")

    assert not violations


def test_adapter_does_not_import_legacy_or_repo_scaffolding_modules():
    violations = []
    for path, module, _ in iter_imports():
        root = module.split(".", 1)[0]
        if root == "trailer_controller":
            violations.append(f"{path.name}: imports legacy trailer_controller module {module}")
        if root == "trailer_ltv_mpc_lateral":
            violations.append(f"{path.name}: imports trailer_ltv_mpc_lateral module {module}")
        if root in FORBIDDEN_TOP_LEVEL_MODULES:
            violations.append(f"{path.name}: imports repo scaffolding module {module}")

    assert not violations


def test_adapter_does_not_contain_copied_controller_module_names():
    runtime_names = {path.stem for path in runtime_python_files()}
    copied = runtime_names & FORBIDDEN_CONTROLLER_INTERNALS

    assert not copied
