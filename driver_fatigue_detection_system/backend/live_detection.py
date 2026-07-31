"""
live_detection.py
=================
Real-time driver monitoring from the webcam.

For every frame the script:
    1. captures the webcam feed,
    2. extracts facial-landmark fatigue features (MediaPipe),
    3. runs the trained ML model to classify the driver state,
    4. computes the fatigue score and accident-risk band (FatigueEngine),
    5. overlays the live telemetry, and
    6. triggers the alert system when fatigue is sustained.

    python live_detection.py
    python live_detection.py --camera 1 --no-sound

Example console / overlay output:
    Driver Status: DROWSY
    Fatigue Score: 78%
    Accident Risk: HIGH
    Prediction Confidence: 74%
"""

from __future__ import annotations

import argparse

from alert_system import AlertSystem
from fatigue_engine import FatigueEngine
from feature_extractor import FeatureExtractor
from utils import (
    FEATURE_COLUMNS,
    STATE_BGR,
    get_logger,
    load_artifacts,
    predict_state,
)

logger = get_logger("live_detection")


def _draw_dashboard(cv2, frame, status, score, risk, confidence, alert_state) -> None:
    """Render the live telemetry overlay onto the frame."""
    h, w = frame.shape[:2]
    color = STATE_BGR.get(status, (255, 255, 255))

    # Flashing danger border.
    if alert_state.flashing:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (60, 60, 255), 14)

    # Telemetry panel.
    panel_h = 132
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (15, 17, 21), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.line(frame, (0, panel_h), (w, panel_h), (42, 50, 66), 2)

    lines = [
        (f"Driver Status: {status}", color),
        (f"Fatigue Score: {score:.0f}%", (245, 247, 250)),
        (f"Accident Risk: {risk}", color),
        (f"Prediction Confidence: {confidence * 100:.0f}%", (148, 163, 184)),
    ]
    y = 30
    for text, c in lines:
        cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.66, c, 2, cv2.LINE_AA)
        y += 30

    if alert_state.active:
        cv2.putText(frame, alert_state.message, (18, h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)


def run(camera_index: int = 0, enable_sound: bool = True) -> None:
    import cv2  # lazy

    model, scaler, encoder = load_artifacts()
    extractor = FeatureExtractor()
    engine = FatigueEngine()
    alerts = AlertSystem(enable_sound=enable_sound)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check the --camera index.")

    logger.info("Live detection started. Press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            features = extractor.extract(frame)

            if features is None:
                cv2.putText(frame, "No face detected", (18, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (148, 163, 184), 2)
                cv2.imshow("Driver Fatigue Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            clean = {k: features[k] for k in FEATURE_COLUMNS}

            # ML model -> driver state + confidence.
            ml_state, confidence = predict_state(model, scaler, encoder, clean)
            # Engine -> interpretable score + risk (state harmonised with ML).
            result = engine.score(clean)
            status = ml_state
            score = result.fatigue_score
            risk = result.risk if status != "DROWSY" else "HIGH"

            alert_state = alerts.evaluate(score, status, risk)
            _draw_dashboard(cv2, frame, status, score, risk, confidence, alert_state)

            cv2.imshow("Driver Fatigue Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()
        logger.info("Live detection stopped.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time driver fatigue monitor.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--no-sound", action="store_true", help="Disable audible alarm.")
    args = parser.parse_args()
    run(camera_index=args.camera, enable_sound=not args.no_sound)


if __name__ == "__main__":
    main()
