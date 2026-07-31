"""
huggingface/app.py
==================
Gradio deployment of the Driver Fatigue Detection & Accident-Risk system for
Hugging Face Spaces (Docker SDK).

Features
--------
* Live webcam capture (streaming) with frame-by-frame fatigue inference.
* Video upload inference with per-frame analysis and an aggregated verdict.
* Annotated output feed (face mesh + telemetry HUD) and a result panel showing
  classification, fatigue score, accident risk and alert state.

The app reuses the exact backend pipeline (MediaPipe feature extraction, the
trained scikit-learn model and the transparent fatigue engine). If no trained
model is present at startup it generates a synthetic dataset and trains one, so
the Space is always functional on a cold build.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

# --- Make the backend package importable -----------------------------------
HF_DIR = Path(__file__).resolve().parent
PROJECT_DIR = HF_DIR.parent
BACKEND_DIR = PROJECT_DIR / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from fatigue_engine import FatigueEngine            # noqa: E402
from feature_extractor import FeatureExtractor      # noqa: E402
from utils import (                                 # noqa: E402
    FEATURE_COLUMNS,
    MODEL_PATH,
    STATE_BGR,
    get_logger,
    load_artifacts,
    predict_state,
)

logger = get_logger("hf_app")
engine = FatigueEngine()


# --------------------------------------------------------------------------- #
#  Model bootstrap
# --------------------------------------------------------------------------- #
def ensure_model() -> None:
    """Train a model from synthetic data if none is bundled with the Space."""
    if MODEL_PATH.exists():
        return
    logger.warning("No trained model found — bootstrapping from synthetic data.")
    from data_collection import generate_synthetic, save_dataset  # noqa: E402
    import train_model  # noqa: E402

    save_dataset(generate_synthetic(4500))
    train_model.main()


ensure_model()
_MODEL, _SCALER, _ENCODER = load_artifacts()
logger.info("Model artefacts loaded for inference.")


# --------------------------------------------------------------------------- #
#  Frame inference + annotation
# --------------------------------------------------------------------------- #
def _annotate(frame_bgr, features, status, score, risk, confidence):
    """Draw the telemetry HUD + face landmarks onto a BGR frame."""
    h, w = frame_bgr.shape[:2]
    color = STATE_BGR.get(status, (255, 255, 255))

    # Landmarks
    lms = features.get("_landmarks")
    if lms is not None:
        for lm in lms:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame_bgr, (x, y), 1, color, -1)

    # Telemetry panel
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, 118), (15, 17, 21), -1)
    cv2.addWeighted(overlay, 0.72, frame_bgr, 0.28, 0, frame_bgr)
    cv2.line(frame_bgr, (0, 118), (w, 118), (42, 50, 66), 2)

    rows = [
        (f"Driver Status: {status}", color),
        (f"Fatigue Score: {score:.0f}%", (245, 247, 250)),
        (f"Accident Risk: {risk}", color),
        (f"Confidence: {confidence * 100:.0f}%", (148, 163, 184)),
    ]
    y = 26
    for text, c in rows:
        cv2.putText(frame_bgr, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
        y += 24

    if status == "DROWSY":
        cv2.rectangle(frame_bgr, (0, 0), (w - 1, h - 1), (60, 60, 255), 10)
    return frame_bgr


def _result_html(status, score, risk, confidence, no_face=False):
    """Build the styled result panel (HTML)."""
    if no_face:
        return (
            "<div class='sentry-result'>"
            "<div class='sentry-state' style='color:#94a3b8'>NO FACE</div>"
            "<div class='sentry-sub'>Position the driver's face within the frame.</div>"
            "</div>"
        )
    color = {"ALERT": "#22c55e", "TIRED": "#ffb020", "DROWSY": "#ff4d4f"}[status]
    risk_color = {"LOW": "#22c55e", "MEDIUM": "#ffb020", "HIGH": "#ff4d4f"}[risk]
    alert = {
        "ALERT": "Driver alert — nominal",
        "TIRED": "Early fatigue signs — stay attentive",
        "DROWSY": "DROWSINESS DETECTED — pull over safely",
    }[status]
    return f"""
    <div class='sentry-result'>
      <div class='sentry-state' style='color:{color}'>{status}</div>
      <div class='sentry-grid'>
        <div><span class='k'>Fatigue Score</span><span class='v'>{score:.0f}%</span></div>
        <div><span class='k'>Accident Risk</span><span class='v' style='color:{risk_color}'>{risk}</span></div>
        <div><span class='k'>Confidence</span><span class='v'>{confidence*100:.0f}%</span></div>
      </div>
      <div class='sentry-alert' style='border-color:{color}55;color:{color}'>{alert}</div>
    </div>
    """


def _infer_frame(frame_bgr, extractor):
    """Run the full inference pipeline on one BGR frame."""
    features = extractor.extract(frame_bgr)
    if features is None:
        return frame_bgr, None
    clean = {k: features[k] for k in FEATURE_COLUMNS}
    status, confidence = predict_state(_MODEL, _SCALER, _ENCODER, clean)
    result = engine.score(clean)
    risk = "HIGH" if status == "DROWSY" else result.risk
    annotated = _annotate(frame_bgr, features, status, result.fatigue_score, risk, confidence)
    payload = {
        "status": status,
        "score": result.fatigue_score,
        "risk": risk,
        "confidence": confidence,
        "features": clean,
    }
    return annotated, payload


# --------------------------------------------------------------------------- #
#  Gradio callbacks
# --------------------------------------------------------------------------- #
_webcam_extractor = FeatureExtractor()


def process_webcam(frame_rgb):
    """Streaming webcam handler. Receives an RGB frame, returns (RGB, HTML)."""
    if frame_rgb is None:
        return None, _result_html(None, 0, None, 0, no_face=True)
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    annotated, payload = _infer_frame(bgr, _webcam_extractor)
    out = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    if payload is None:
        return out, _result_html(None, 0, None, 0, no_face=True)
    return out, _result_html(payload["status"], payload["score"], payload["risk"], payload["confidence"])


def process_video(video_path, progress=gr.Progress()):
    """Analyse an uploaded video and return an annotated clip + verdict."""
    if not video_path:
        return None, _result_html(None, 0, None, 0, no_face=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    out_path = str(HF_DIR / "annotated_output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    extractor = FeatureExtractor()
    scores: list[float] = []
    states: list[str] = []
    idx = 0
    last_payload = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        annotated, payload = _infer_frame(frame, extractor)
        if payload is not None:
            scores.append(payload["score"])
            states.append(payload["status"])
            last_payload = payload
        writer.write(annotated)
        if total:
            progress(idx / total, desc="Analysing driver footage")

    cap.release()
    writer.release()
    extractor.close()

    if not scores:
        return out_path, _result_html(None, 0, None, 0, no_face=True)

    avg_score = float(np.mean(scores))
    # Worst-case driver state observed across the clip drives the verdict.
    worst = "ALERT"
    for s in states:
        if s == "DROWSY":
            worst = "DROWSY"
            break
        if s == "TIRED":
            worst = "TIRED"
    risk = "HIGH" if worst == "DROWSY" else ("MEDIUM" if worst == "TIRED" else "LOW")
    drowsy_pct = 100.0 * states.count("DROWSY") / len(states)
    conf = last_payload["confidence"] if last_payload else 0.7

    html = _result_html(worst, avg_score, risk, conf)
    html += (
        f"<div class='sentry-foot'>Frames analysed: {len(states)} · "
        f"Drowsy frames: {drowsy_pct:.0f}% · Peak score: {max(scores):.0f}%</div>"
    )
    return out_path, html


# --------------------------------------------------------------------------- #
#  UI
# --------------------------------------------------------------------------- #
CUSTOM_CSS = """
:root, .gradio-container { background: #0f1115 !important; }
.gradio-container { font-family: 'Inter', system-ui, sans-serif !important; color: #f5f7fa; }
#hdr { display:flex; align-items:center; gap:12px; padding:6px 2px 14px; }
#hdr .mark { width:38px;height:38px;border-radius:9px;background:rgba(79,140,255,0.14);
  border:1px solid rgba(79,140,255,0.3); display:grid; place-items:center; }
#hdr h1 { font-size:18px; margin:0; letter-spacing:0.04em; }
#hdr p { margin:0; font-size:12px; color:#94a3b8; }
.sentry-result { background:#171c24; border:1px solid #2a3242; border-radius:12px; padding:18px; }
.sentry-state { font-size:34px; font-weight:800; letter-spacing:0.04em; }
.sentry-grid { display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px; margin:14px 0; }
.sentry-grid .k { display:block; font-size:11px; text-transform:uppercase; letter-spacing:0.1em; color:#94a3b8; }
.sentry-grid .v { display:block; font-size:20px; font-weight:700; font-family:'JetBrains Mono',monospace; }
.sentry-alert { margin-top:8px; padding:10px 12px; border:1px solid; border-radius:8px;
  font-weight:600; font-size:13px; background:rgba(255,255,255,0.02); }
.sentry-foot { margin-top:10px; font-size:12px; color:#94a3b8; }
.footer { color:#94a3b8; font-size:11px; }
"""

HEADER = """
<div id='hdr'>
  <span class='mark'>
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#4f8cff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 2 4 6v6c0 5 3.5 8 8 10 4.5-2 8-5 8-10V6l-8-4Z"/><path d="M9 12l2 2 4-4"/>
    </svg>
  </span>
  <div>
    <h1>SENTRY · Driver Fatigue Intelligence</h1>
    <p>Real-time fatigue detection &amp; accident-risk prediction · MediaPipe + scikit-learn</p>
  </div>
</div>
"""

with gr.Blocks(css=CUSTOM_CSS, title="SENTRY · Driver Fatigue Intelligence",
               theme=gr.themes.Base()) as demo:
    gr.HTML(HEADER)

    with gr.Tabs():
        with gr.Tab("Live Webcam"):
            with gr.Row():
                with gr.Column(scale=3):
                    cam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy",
                                      label="Driver camera")
                    cam_out = gr.Image(label="Processed feed", type="numpy")
                with gr.Column(scale=2):
                    cam_result = gr.HTML(_result_html(None, 0, None, 0, no_face=True))
            cam_in.stream(process_webcam, inputs=cam_in, outputs=[cam_out, cam_result],
                          stream_every=0.3, show_progress="hidden")

        with gr.Tab("Video Upload"):
            with gr.Row():
                with gr.Column(scale=3):
                    vid_in = gr.Video(label="Upload driver footage", sources=["upload"])
                    vid_btn = gr.Button("Analyse Footage", variant="primary")
                    vid_out = gr.Video(label="Annotated analysis")
                with gr.Column(scale=2):
                    vid_result = gr.HTML(_result_html(None, 0, None, 0, no_face=True))
            vid_btn.click(process_video, inputs=vid_in, outputs=[vid_out, vid_result])

    gr.HTML(
        "<p class='footer'>Academic prototype · target accuracy 0.74–0.80 · "
        "Not a certified safety device. Always prioritise real-world judgement.</p>"
    )


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
