"""
utils.py
========
Shared configuration, constants and small helper utilities for the
Driver Fatigue Detection & Accident Risk Prediction System.

This module deliberately has **no heavy dependencies** (no OpenCV / MediaPipe)
so that the data-generation, training and evaluation pipeline can run on any
Python environment, while the vision modules import their own heavy deps lazily.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
#  Paths
# --------------------------------------------------------------------------- #
BACKEND_DIR: Path = Path(__file__).resolve().parent
PROJECT_DIR: Path = BACKEND_DIR.parent

import tempfile

DATASET_DIR: Path = BACKEND_DIR / "dataset"
# Trained artefacts ship with the repo in backend/models.
MODELS_DIR: Path = BACKEND_DIR / "models"
# Writable cache for downloads (serverless hosts have a read-only code dir).
CACHE_DIR: Path = Path(tempfile.gettempdir()) / "ai_driver_models"

DATASET_CSV: Path = DATASET_DIR / "fatigue_dataset.csv"

MODEL_PATH: Path = MODELS_DIR / "fatigue_model.joblib"
SCALER_PATH: Path = MODELS_DIR / "scaler.joblib"
ENCODER_PATH: Path = MODELS_DIR / "label_encoder.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"
CONF_MATRIX_PATH: Path = MODELS_DIR / "confusion_matrix.csv"

for _d in (DATASET_DIR, MODELS_DIR, CACHE_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass  # read-only filesystem (e.g. Vercel); bundled files are still readable

# --------------------------------------------------------------------------- #
#  Classes & features
# --------------------------------------------------------------------------- #
# Driver state classes, ordered from safe -> dangerous.
CLASS_NAMES: list[str] = ["ALERT", "TIRED", "DROWSY"]

# Physiological signals used to train the classifier. `fatigue_score` is a
# deterministic function of these signals and is intentionally **excluded** from
# the training features to avoid label leakage / artificially inflated accuracy.
FEATURE_COLUMNS: list[str] = [
    "eye_aspect_ratio",
    "blink_rate",
    "mouth_ratio",
    "head_tilt",
    "eye_closure_duration",
    "face_direction",
]

# Full CSV schema (features + engineered score + target label).
DATASET_COLUMNS: list[str] = FEATURE_COLUMNS + ["fatigue_score", "fatigue_label"]

# --------------------------------------------------------------------------- #
#  Transport-intelligence colour system (kept in sync with the frontend)
# --------------------------------------------------------------------------- #
COLORS: dict[str, str] = {
    "background": "#0f1115",
    "surface": "#171c24",
    "border": "#2a3242",
    "text": "#f5f7fa",
    "muted": "#94a3b8",
    "accent": "#4f8cff",
    "danger": "#ff4d4f",
    "warning": "#ffb020",
    "success": "#22c55e",
}

# Per-state colour used by the live OpenCV overlay (BGR for OpenCV).
STATE_BGR: dict[str, tuple[int, int, int]] = {
    "ALERT": (94, 197, 34),     # success green
    "TIRED": (32, 176, 255),    # warning amber
    "DROWSY": (79, 77, 255),    # danger red
}

# --------------------------------------------------------------------------- #
#  Fatigue scoring thresholds  (fatigue_score is 0-100)
# --------------------------------------------------------------------------- #
SCORE_TIRED_THRESHOLD: float = 40.0     # >= -> at least TIRED
SCORE_DROWSY_THRESHOLD: float = 68.0    # >= -> DROWSY

# Accident-risk banding (driven by fatigue score + state).
RISK_MEDIUM_THRESHOLD: float = 45.0
RISK_HIGH_THRESHOLD: float = 70.0

# Alerting
ALERT_SCORE_THRESHOLD: float = 70.0     # trigger alarm at / above this score
ALERT_COOLDOWN_SECONDS: float = 4.0     # min gap between repeated alarms

# --------------------------------------------------------------------------- #
#  MediaPipe FaceMesh landmark indices (468-point model)
# --------------------------------------------------------------------------- #
# Six-point eye model (p1..p6) used for the Eye Aspect Ratio (EAR).
LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Mouth points for the Mouth Aspect Ratio (MAR) — vertical / horizontal lips.
MOUTH_EAR = [61, 39, 0, 269, 291, 405, 17, 181]
# Simplified: outer corners + top/bottom lip centres.
MOUTH_LEFT, MOUTH_RIGHT = 61, 291
MOUTH_TOP, MOUTH_BOTTOM = 13, 14

# Reference points for head pose (roll / yaw) estimation.
NOSE_TIP = 1
CHIN = 152
LEFT_FACE = 234
RIGHT_FACE = 454
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263

# Blink / drowsiness detection thresholds (operating on raw EAR/MAR).
EAR_BLINK_THRESHOLD: float = 0.20       # below -> eye considered closed (calibrated for legacy tracker)
MAR_YAWN_THRESHOLD: float = 0.60        # above -> mouth considered open (yawn)

# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def euclidean(p1, p2) -> float:
    """Euclidean distance between two 2D/3D points (sequences)."""
    a = np.asarray(p1, dtype=np.float64)
    b = np.asarray(p2, dtype=np.float64)
    return float(np.linalg.norm(a - b))


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp a value into [low, high]."""
    return float(max(low, min(high, value)))


def score_to_state(score: float) -> str:
    """Map a 0-100 fatigue score to a driver-state class."""
    if score >= SCORE_DROWSY_THRESHOLD:
        return "DROWSY"
    if score >= SCORE_TIRED_THRESHOLD:
        return "TIRED"
    return "ALERT"


def score_to_risk(score: float, state: str | None = None) -> str:
    """Map a fatigue score (and optional state) to an accident-risk band."""
    if state == "DROWSY" or score >= RISK_HIGH_THRESHOLD:
        return "HIGH"
    if state == "TIRED" or score >= RISK_MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def load_artifacts():
    """Load the trained model, scaler and label encoder from ``models/``.

    Returns a tuple ``(model, scaler, encoder)``. Raises ``FileNotFoundError``
    with an actionable message if the model has not been trained yet.
    """
    import joblib
    import io

    missing = [p for p in (MODEL_PATH, SCALER_PATH, ENCODER_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Trained model artefacts not found. Run `python train_model.py` first. "
            f"Missing: {', '.join(str(p) for p in missing)}"
        )
    
    # Read into memory first to bypass Windows OneDrive "Errno 22" on mmap
    with open(MODEL_PATH, "rb") as f:
        model = joblib.load(io.BytesIO(f.read()))
    with open(SCALER_PATH, "rb") as f:
        scaler = joblib.load(io.BytesIO(f.read()))
    with open(ENCODER_PATH, "rb") as f:
        encoder = joblib.load(io.BytesIO(f.read()))
        
    return model, scaler, encoder


def predict_state(model, scaler, encoder, features: dict) -> tuple[str, float]:
    """Run the ML classifier on a feature dict.

    Returns ``(predicted_state, confidence)`` where confidence is the model's
    probability for the winning class (falls back to 1.0 if unavailable).
    """
    row = np.array([[float(features[name]) for name in FEATURE_COLUMNS]], dtype=np.float64)
    row_scaled = scaler.transform(row)
    pred_idx = int(model.predict(row_scaled)[0])
    state = str(encoder.inverse_transform([pred_idx])[0])
    confidence = 1.0
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(row_scaled)[0]
        confidence = float(np.max(proba))
    return state, confidence


def get_logger(name: str = "fatigue") -> logging.Logger:
    """Return a configured module logger (idempotent)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)-7s %(name)s :: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(os.environ.get("FATIGUE_LOG_LEVEL", "INFO"))
        logger.propagate = False
    return logger
