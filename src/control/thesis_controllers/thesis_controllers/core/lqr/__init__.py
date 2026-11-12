"""Public controller API shared by simulation and the AgileX adapters."""

# ruff: noqa: N999 -- source folder LQR is installed under the thesis_lqr name.

from .lqr_controller import LQRConfig, TrailerState, VehicleGeometry
from .reference_tracking import (
    ArticulatedLQRController,
    ArticulatedReferenceState,
    ArticulatedTrackingCommand,
    GovernedArticulatedReference,
    TrackingGeometry,
    advance_reference_station,
    govern_reference,
    reference_state_space,
)
from .two_input_lqr import TwoInputConfig, TwoInputLQRController

__all__ = [
    "ArticulatedLQRController",
    "ArticulatedReferenceState",
    "ArticulatedTrackingCommand",
    "GovernedArticulatedReference",
    "LQRConfig",
    "TrackingGeometry",
    "TrailerState",
    "TwoInputConfig",
    "TwoInputLQRController",
    "VehicleGeometry",
    "advance_reference_station",
    "govern_reference",
    "reference_state_space",
]
