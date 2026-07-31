"""
fatigue_engine.py
=================
Deterministic fatigue-scoring engine.

The engine converts the raw physiological features (EAR, blink rate, yawning,
head tilt, eye-closure duration, gaze direction) into a single interpretable
``fatigue_score`` in the range 0-100, plus a driver-state label and an
accident-risk band.

The engine plays two roles:

1. **Auto-labelling** the webcam dataset (``data_collection.py``).
2. Producing the human-readable *score* / *risk* shown next to the machine
   learning model's *class prediction* during live inference.

It is intentionally transparent (a weighted, normalised combination of signals)
so the resulting dataset is academically defensible, while the actual driver
state classification is delegated to a trained ML model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from utils import (
    clamp,
    score_to_risk,
    score_to_state,
)


# Normalisation envelopes: (best_case, worst_case) for each signal.
# Values are mapped to a 0..1 "contribution" via linear interpolation.
_ENVELOPES = {
    # Eyes wide open (0.29) -> eyes shut (0.15).  Inverted (lower EAR = worse).
    "eye_aspect_ratio": (0.29, 0.15),
    # Healthy blink cadence (16/min) -> abnormal (very high OR very low handled
    # separately); here we penalise deviation from a comfortable band.
    "blink_rate": (16.0, 35.0),
    # Closed mouth for this user/lighting (0.35) -> wide yawn (0.90).
    "mouth_ratio": (0.35, 0.90),
    # Level head (4 deg) -> heavy nod / slump (25 deg).
    "head_tilt": (4.0, 25.0),
    # No closure (0.05 s) -> sustained micro-sleep (1.6 s).
    "eye_closure_duration": (0.05, 1.6),
    # Facing forward (6 deg) -> head turned away (30 deg).
    "face_direction": (6.0, 30.0),
}

# Relative importance of each signal in the composite score (sums to 1.0).
_WEIGHTS = {
    "eye_closure_duration": 0.28,
    "eye_aspect_ratio": 0.22,
    "mouth_ratio": 0.18,
    "blink_rate": 0.12,
    "head_tilt": 0.12,
    "face_direction": 0.08,
}


def _normalise(name: str, value: float) -> float:
    """Map a raw signal to a 0..1 fatigue contribution."""
    best, worst = _ENVELOPES[name]
    if name == "blink_rate":
        # Comfortable cadence ~12-20/min. Penalise deviation in both directions
        # (too few -> micro-sleeps, too many -> eye strain / fluttering).
        comfortable = 16.0
        deviation = abs(value - comfortable)
        return clamp(deviation / (worst - best), 0.0, 1.0)
    span = worst - best
    if span == 0:
        return 0.0
    contribution = (value - best) / span
    return clamp(contribution, 0.0, 1.0)


@dataclass
class FatigueResult:
    """Container for a single fatigue assessment."""

    fatigue_score: float
    state: str
    risk: str
    contributions: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "fatigue_score": round(self.fatigue_score, 1),
            "state": self.state,
            "risk": self.risk,
            "contributions": {k: round(v, 3) for k, v in self.contributions.items()},
        }


class FatigueEngine:
    """Transparent, weighted fatigue-scoring engine."""

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.weights = weights or dict(_WEIGHTS)

    def score(self, features: dict[str, float]) -> FatigueResult:
        """Compute fatigue score, state and accident risk from features."""
        contributions: dict[str, float] = {}
        total = 0.0
        for name, weight in self.weights.items():
            raw = float(features.get(name, 0.0))
            contribution = _normalise(name, raw)
            contributions[name] = contribution
            total += weight * contribution

        fatigue_score = clamp(total * 100.0, 0.0, 100.0)
        state = score_to_state(fatigue_score)
        risk = score_to_risk(fatigue_score, state)
        return FatigueResult(
            fatigue_score=fatigue_score,
            state=state,
            risk=risk,
            contributions=contributions,
        )

    def fatigue_score(self, features: dict[str, float]) -> float:
        """Convenience accessor returning just the 0-100 score."""
        return self.score(features).fatigue_score


__all__ = ["FatigueEngine", "FatigueResult"]
