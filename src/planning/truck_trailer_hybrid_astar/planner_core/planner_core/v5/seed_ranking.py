"""Opt-in seed ordering with a fixed, pre-solve numerical feature contract.

The model only ranks the first eight baseline phase-A seeds. It cannot remove
seeds, change shooting problems, or bypass authoritative validation.
LightGBM is imported only when explicitly constructing the optional orderer.
"""

from __future__ import annotations

import math
import time

import numpy as np

from planner_core.common import trailer_rear_axle_position, wrap_to_pi

WINDOW = 8
SCALAR_NAMES = (
    "signed_articulation_rad", "steering_rad", "current_direction",
    "goal_relative_x_m", "goal_relative_y_m", "goal_relative_trailer_heading_rad",
    "required_arrival_direction",
)
GEOMETRY_NAMES = (
    "truck_wheelbase", "hitch_offset", "trailer_wheelbase", "truck_width",
    "truck_front_overhang", "truck_rear_overhang", "trailer_width",
    "trailer_front_overhang", "trailer_rear_overhang", "collision_margin",
)
FEATURE_NAMES = (
    *SCALAR_NAMES, *GEOMETRY_NAMES, "family_R", "family_FR",
    "source_exit", "source_geometry", "source_cache", "log_prescreen_cost",
    "section_count",
    *(f"{block}_{index}" for block in ("length", "steering", "normalized_length", "normalized_steering")
      for index in range(6)),
)


def seed_features(*, family, source, vector, lower, upper, prescreen_cost, scalar_features, geometry):
    """Identical feature extraction for captured rows and runtime candidates."""
    if family not in {"R", "FR"} or source not in {"exit", "geometry", "cache"}:
        raise ValueError("seed family/source outside model contract")
    vector, lower, upper = (np.asarray(values, dtype=float) for values in (vector, lower, upper))
    expected = 6 if family == "R" else 12
    if any(values.shape != (expected,) for values in (vector, lower, upper)):
        raise ValueError("unexpected shooting vector dimension")
    if not all(np.isfinite(values).all() for values in (vector, lower, upper)) or np.any(upper <= lower):
        raise ValueError("invalid shooting parameters/bounds")
    cost = float(prescreen_cost)
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("prescreen must have a measured finite nonnegative cost")
    features = [float(scalar_features[name]) for name in SCALAR_NAMES]
    features.extend(float(geometry[name] if isinstance(geometry, dict) else getattr(geometry, name))
                    for name in GEOMETRY_NAMES)
    features.extend([float(family == "R"), float(family == "FR"),
                     *(float(source == name) for name in ("exit", "geometry", "cache")),
                     math.log1p(cost), expected // 2])
    count = expected // 2
    normalized = (vector - lower) / (upper - lower)
    for values in (vector[:count], vector[count:], normalized[:count], normalized[count:]):
        features.extend([*values, *([math.nan] * (6 - count))])
    result = np.asarray(features, dtype=float)
    if not np.isfinite(result[:24]).all():
        raise ValueError("nonfinite state/geometry features")
    return result


def problem_seed_features(problem, seed, prescreen_cost):
    start, goal, geometry = problem.start, problem.goal_state, problem.geometry
    x, y = trailer_rear_axle_position(start, geometry)
    gx, gy = trailer_rear_axle_position(goal, geometry)
    dx, dy = gx - x, gy - y
    cosine, sine = math.cos(start.psi2), math.sin(start.psi2)
    scalar = dict(zip(SCALAR_NAMES, (
        start.gamma, problem.start_steering, problem.start_direction,
        cosine * dx + sine * dy, -sine * dx + cosine * dy,
        wrap_to_pi(goal.psi2 - start.psi2), problem.family.gears[-1],
    ), strict=True))
    return seed_features(family=seed.family, source=seed.source, vector=seed.vector,
                         lower=problem.lower, upper=problem.upper, prescreen_cost=prescreen_cost,
                         scalar_features=scalar, geometry=geometry)


class LightGBMSeedOrderer:
    """Loaded outside planning; prediction time remains inside its deadline."""

    def __init__(self, model_path):
        import lightgbm

        self.model = lightgbm.Booster(model_file=str(model_path))
        if self.model.feature_name() != list(FEATURE_NAMES):
            raise ValueError("model feature schema does not match runtime")
        self.diagnostics = []

    def __call__(self, features):
        scores = np.asarray(self.model.predict(features, num_threads=1), dtype=float)
        if scores.shape != (len(features),) or not np.isfinite(scores).all():
            raise ValueError("invalid ranking scores")
        order = sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))
        return order, scores.tolist()


class CostAwareLightGBMSeedOrderer:
    """Rank by predicted probability of validity per expected solve evaluation."""

    def __init__(self, validity_model_path, effort_model_path):
        import lightgbm

        self.validity_model = lightgbm.Booster(model_file=str(validity_model_path))
        self.effort_model = lightgbm.Booster(model_file=str(effort_model_path))
        expected = list(FEATURE_NAMES)
        if self.validity_model.feature_name() != expected or self.effort_model.feature_name() != expected:
            raise ValueError("model feature schema does not match runtime")
        if self.validity_model.params.get("objective") != "binary":
            raise ValueError("validity model must use the binary objective")
        if self.effort_model.params.get("objective") not in {"regression", "regression_l2", "l2"}:
            raise ValueError("effort model must use an L2 regression objective")
        self.diagnostics = []
        self.last_components = None

    def __call__(self, features):
        probabilities = np.asarray(self.validity_model.predict(features, num_threads=1), dtype=float)
        effort = np.asarray(self.effort_model.predict(features, num_threads=1), dtype=float)
        if (probabilities.shape != (len(features),) or effort.shape != (len(features),)
                or not np.isfinite(probabilities).all() or not np.isfinite(effort).all()):
            raise ValueError("invalid cost-aware predictions")
        if np.any((probabilities < 0.0) | (probabilities > 1.0)):
            raise ValueError("validity predictions must be probabilities")
        evaluations = np.clip(effort, 1.0, 2000.0)
        scores = probabilities / evaluations
        order = sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))
        self.last_components = {
            "validity_probability": probabilities.tolist(),
            "predicted_evaluations": evaluations.tolist(),
        }
        return order, scores.tolist()


def reorder_window(ordered, problems, costs, orderer):
    """Fail closed to baseline order; accept only a complete window permutation."""
    begun = time.perf_counter()
    event = {"status": "fallback", "window": min(WINDOW, len(ordered))}
    try:
        window = ordered[:WINDOW]
        features = np.stack([problem_seed_features(problems[key], seed, costs[(key, id(seed))])
                             for key, seed in window])
        indices, scores = orderer(features)
        indices = list(indices)
        if (any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
                for index in indices) or sorted(indices) != list(range(len(window)))):
            raise ValueError("orderer must return an exact window permutation")
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (len(window),) or not np.isfinite(scores).all():
            raise ValueError("orderer returned invalid scores")
        ordered = [window[index] for index in indices] + ordered[len(window):]
        event.update(status="applied", permutation=[int(i) for i in indices], scores=scores.tolist(),
                     changed=indices != list(range(len(window))))
        components = getattr(orderer, "last_components", None)
        if isinstance(components, dict):
            event["score_components"] = components
    except Exception as exc:
        event.update(reason=f"{type(exc).__name__}: {exc}")
    event["seconds"] = time.perf_counter() - begun
    diagnostics = getattr(orderer, "diagnostics", None)
    if isinstance(diagnostics, list):
        diagnostics.append(event)
    return ordered
