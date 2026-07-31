"""
server.py
=========
Lightweight FastAPI inference service for the dashboard.

Endpoints
---------
GET  /health           -> service + model status
GET  /api/metrics      -> training metrics (models/metrics.json)
POST /api/predict      -> classify a feature vector (real ML inference)
POST /api/predict_frame-> classify a base64 webcam frame (needs MediaPipe)
GET  /                 -> serves the static frontend dashboard

The static frontend can run fully on its own (client-side telemetry engine);
when this API is reachable it upgrades to genuine model-backed predictions.

    uvicorn server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import json

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fatigue_engine import FatigueEngine
from utils import (
    FEATURE_COLUMNS,
    METRICS_PATH,
    PROJECT_DIR,
    get_logger,
    load_artifacts,
    predict_state,
)

logger = get_logger("server")

app = FastAPI(title="Driver Fatigue & Accident-Risk API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine = FatigueEngine()
_model = _scaler = _encoder = None
_extractor = None


def _get_model():
    global _model, _scaler, _encoder
    if _model is None:
        _model, _scaler, _encoder = load_artifacts()
    return _model, _scaler, _encoder


class Features(BaseModel):
    eye_aspect_ratio: float = Field(..., ge=0)
    blink_rate: float = Field(..., ge=0)
    mouth_ratio: float = Field(..., ge=0)
    head_tilt: float = Field(..., ge=0)
    eye_closure_duration: float = Field(..., ge=0)
    face_direction: float = Field(..., ge=0)

    def as_dict(self) -> dict:
        return {k: float(getattr(self, k)) for k in FEATURE_COLUMNS}


class FramePayload(BaseModel):
    image: str  # base64-encoded JPEG/PNG (optionally a data: URL)


def _assess(features: dict) -> dict:
    """Run ML classification + engine scoring and build a response payload."""
    model, scaler, encoder = _get_model()
    row = np.array([[float(features[k]) for k in FEATURE_COLUMNS]], dtype=np.float64)
    rs = scaler.transform(row)
    classes = list(encoder.classes_)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(rs)[0]
        idx = int(np.argmax(proba))
        state = str(classes[idx])
        confidence = float(proba[idx])
        pmap = {c: float(proba[j]) for j, c in enumerate(classes)}
    else:
        idx = int(model.predict(rs)[0])
        state = str(classes[idx])
        confidence = 1.0
        pmap = {state: 1.0}

    # Model-belief fatigue score (0-100), consistent with the predicted class —
    # works across feature scales (synthetic or real-face) unlike the engine score.
    model_score = (
        pmap.get("ALERT", 0.0) * 12.0
        + pmap.get("TIRED", 0.0) * 55.0
        + pmap.get("DROWSY", 0.0) * 90.0
    )
    result = _engine.score(features)
    risk = "HIGH" if state == "DROWSY" else result.risk
    return {
        "status": state,
        "fatigue_score": round(model_score, 1),
        "accident_risk": risk,
        "confidence": round(confidence, 3),
        "features": {k: round(v, 4) for k, v in features.items()},
        "contributions": {k: round(v, 3) for k, v in result.contributions.items()},
    }


@app.get("/health")
def health() -> dict:
    model_ready = True
    try:
        _get_model()
    except FileNotFoundError:
        model_ready = False
    # Real-frame (webcam) inference needs OpenCV + MediaPipe on the server.
    frame_inference = False
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401

        frame_inference = True
    except Exception:
        frame_inference = False
    return {
        "status": "ok",
        "model_ready": model_ready,
        "frame_inference": frame_inference,
    }


@app.get("/api/metrics")
def metrics() -> dict:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="Train the model first.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.post("/api/predict")
def predict(features: Features) -> dict:
    try:
        return _assess(features.as_dict())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/predict_frame")
def predict_frame(payload: FramePayload) -> dict:
    """Classify a single webcam frame (requires OpenCV + MediaPipe)."""
    global _extractor
    try:
        import cv2  # lazy

        from feature_extractor import FeatureExtractor
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="OpenCV/MediaPipe not installed on the server; use /api/predict.",
        )

    raw = payload.image.split(",", 1)[-1]
    try:
        buf = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image.")
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    if _extractor is None:
        _extractor = FeatureExtractor()
    features = _extractor.extract(frame)
    if features is None:
        return {"status": "NO_FACE", "fatigue_score": 0.0, "accident_risk": "LOW",
                "confidence": 0.0, "features": {}, "contributions": {}}
    clean = {k: features[k] for k in FEATURE_COLUMNS}
    res = _assess(clean)
    if "_landmarks" in features:
        res["features"]["_landmarks"] = [{"x": p.x, "y": p.y} for p in features["_landmarks"]]
    return res


# --- Static frontend (mounted last so API routes take precedence) --------
_frontend = PROJECT_DIR / "frontend"
if _frontend.exists():
    app.mount("/", StaticFiles(directory=str(_frontend), html=True), name="frontend")
    logger.info("Serving frontend from %s", _frontend)
