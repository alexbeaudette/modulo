"""Propagation-resolution comparison utilities for the forward lattice."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .control_space_lattice import FrenetLatticeParameters


@dataclass(frozen=True)
class PropagationResolutionResult:
    resolution: float
    success: bool
    collision_or_failure_reason: str
    maximum_articulation: float | None
    runtime_seconds: float
    state_count: int
    terminal_state: object | None
    production_feasible: bool
    accumulated_cost: float
    selected_states: tuple[object, ...]
    selected_steering: tuple[float, ...]


def compare_propagation_resolutions(
    planner,
    initial_state,
    geometry,
    reference,
    *,
    parameters: FrenetLatticeParameters | None = None,
    collision_checker=None,
    resolutions: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20),
) -> tuple[PropagationResolutionResult, ...]:
    """Run a supplied compatible planner without altering its base parameters."""

    base = parameters or FrenetLatticeParameters()
    output = []
    for resolution in resolutions:
        current = replace(base, propagation_resolution=float(resolution))
        result = planner(
            initial_state,
            geometry,
            reference,
            parameters=current,
            collision_checker=collision_checker,
        )
        output.append(
            PropagationResolutionResult(
                resolution=float(resolution),
                success=bool(result.success),
                collision_or_failure_reason=str(result.failure_reason),
                maximum_articulation=(
                    max(abs(state.gamma) for state in result.states)
                    if result.states
                    else None
                ),
                runtime_seconds=float(result.runtime_seconds),
                state_count=len(result.states),
                terminal_state=result.states[-1] if result.states else None,
                production_feasible=bool(result.production_feasible),
                accumulated_cost=float(result.accumulated_cost),
                selected_states=tuple(result.states),
                selected_steering=tuple(result.steering),
            )
        )
    return tuple(output)


__all__ = [
    "PropagationResolutionResult",
    "compare_propagation_resolutions",
]
