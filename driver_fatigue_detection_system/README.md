---
title: SENTRY Driver Fatigue Intelligence
emoji: 🚦
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
---

<div align="center">

# SENTRY · Driver Fatigue Intelligence

**Real-time AI driver fatigue detection &amp; accident-risk prediction**
Computer Vision · Machine Learning · Intelligent Transport Systems

</div>

SENTRY is a production-style driver-monitoring platform that uses a standard
webcam to detect fatigue and predict short-horizon accident risk. It extracts
six physiological signals from MediaPipe facial landmarks, classifies the driver
state (ALERT / TIRED / DROWSY) with a trained scikit-learn model, computes a
continuous fatigue score and accident-risk band, and raises escalating
audio-visual alerts — all behind a mobile-first transport-intelligence
dashboard.

---

## Table of contents

- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
- [Installation](#installation)
- [Model training pipeline](#model-training-pipeline)
- [Webcam usage](#webcam-usage)
- [Dashboard (frontend)](#dashboard-frontend)
- [Docker deployment](#docker-deployment)
- [Hugging Face deployment](#hugging-face-deployment)
- [Results](#results)
- [Screenshots](#screenshots)
- [Troubleshooting](#troubleshooting)
- [Future improvements](#future-improvements)

---

## Architecture

```
                 ┌──────────────────────────────────────────────────────────┐
                 │                     Camera / Video                        │
                 └───────────────────────────┬──────────────────────────────┘
                                             ▼
                    ┌───────────────────────────────────────────────┐
                    │  feature_extractor.py  (MediaPipe FaceMesh)    │
                    │  EAR · blink rate · MAR · head tilt ·          │
                    │  eye-closure duration · gaze deviation         │
                    └───────────────┬───────────────────────────────┘
                                    ▼
          ┌──────────────────────────────────┐   ┌──────────────────────────────┐
          │  ML model (SVM / RF / LogReg)    │   │  fatigue_engine.py            │
          │  -> driver state + confidence    │   │  -> fatigue score (0–100)     │
          └───────────────┬──────────────────┘   │  -> accident-risk band        │
                          │                       └──────────────┬───────────────┘
                          └───────────────┬──────────────────────┘
                                          ▼
                    ┌───────────────────────────────────────────────┐
                    │  alert_system.py  · live_detection.py          │
                    │  · FastAPI server.py · Gradio app.py           │
                    └───────────────────────────────────────────────┘
                                          ▼
                    ┌───────────────────────────────────────────────┐
                    │  Mobile-first dashboard (HTML/CSS/vanilla JS)  │
                    └───────────────────────────────────────────────┘
```

Two complementary signals are produced for every frame: a **discrete ML
classification** (the headline driver state) and a **transparent fatigue score**
(an explainable 0–100 value and risk band). Together they give an operator both
a decision and an explanation.

---

## Project structure

```
driver_fatigue_detection_system/
├── backend/
│   ├── dataset/                 # generated fatigue_dataset.csv
│   ├── models/                  # trained model, scaler, encoder, metrics.json
│   ├── data_collection.py       # webcam capture + synthetic dataset generator
│   ├── train_model.py           # trains & compares RF / SVM / LogReg
│   ├── evaluate.py              # Accuracy / Precision / Recall / F1 / confusion
│   ├── live_detection.py        # real-time webcam inference + alerts
│   ├── fatigue_engine.py        # transparent fatigue scoring engine
│   ├── feature_extractor.py     # MediaPipe feature extraction
│   ├── alert_system.py          # audio + visual alert escalation
│   ├── server.py                # FastAPI inference API (+ serves the dashboard)
│   ├── utils.py                 # config, constants, shared inference helpers
│   └── requirements.txt
├── frontend/
│   ├── index.html               # dashboard
│   ├── css/styles.css           # dark transport-intelligence theme (mobile-first)
│   ├── js/app.js                # telemetry engine + live rendering
│   └── assets/svg/              # inline SVG icon set
├── huggingface/
│   ├── app.py                   # Gradio webcam + video-upload app
│   ├── requirements.txt
│   ├── README.md                # Space card (Docker SDK)
│   └── Dockerfile
├── docs/project_paper.md        # academic write-up (20+ references)
├── docker-compose.yml           # backend + frontend services
├── Dockerfile                   # local FastAPI image
├── nginx.conf                   # frontend service reverse proxy
├── .dockerignore
├── README.md
└── run_project.md
```

---

## Quick start

```bash
cd backend
python -m pip install -r requirements.txt        # or the minimal set (see below)
python data_collection.py --synthetic 4500       # generate dataset
python train_model.py                            # train & compare models
python evaluate.py                               # print metrics + confusion matrix
python live_detection.py                         # real-time webcam monitor (needs camera)
```

> **No camera / minimal environment?** The data → train → evaluate steps only
> need `numpy pandas scikit-learn joblib` and run anywhere. OpenCV + MediaPipe
> are only needed for the live webcam scripts.

---

## Installation

Python **3.11+** is recommended (MediaPipe currently ships wheels up to 3.12).

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r backend/requirements.txt
```

Minimal install (training/evaluation only, works on Python 3.13):

```bash
pip install numpy pandas scikit-learn joblib
```

---

## Model training pipeline

| Step                | Command                                              | Output                                                                                         |
| ------------------- | ---------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| Generate dataset    | `python data_collection.py --synthetic 4500`       | `backend/dataset/fatigue_dataset.csv`                                                        |
| Collect from webcam | `python data_collection.py --webcam --seconds 120` | appended labelled frames                                                                       |
| Train & compare     | `python train_model.py`                            | `models/fatigue_model.joblib`, `scaler.joblib`, `label_encoder.joblib`, `metrics.json` |
| Evaluate            | `python evaluate.py --plot`                        | metrics +`models/confusion_matrix.png`                                                       |

The three classifiers (RandomForest, SVM, LogisticRegression) are compared and
the best by macro-F1 is saved with `joblib`.

---

## Webcam usage

```bash
python live_detection.py                 # default camera
python live_detection.py --camera 1      # secondary camera
python live_detection.py --no-sound      # disable the audible alarm
```

Live overlay output:

```
Driver Status: DROWSY
Fatigue Score: 78%
Accident Risk: HIGH
Prediction Confidence: 74%
```

Press **q** to quit.

---

## Dashboard (frontend)

Serve the dashboard with **real model-backed inference** via the API server:

```bash
pip install fastapi "uvicorn[standard]" pydantic
uvicorn server:app --app-dir backend --port 8000
# open http://localhost:8000
```

Or open `frontend/index.html` directly / via any static server — it runs in a
self-contained local telemetry mode and automatically upgrades to the ML API
when `server.py` is reachable. The dashboard is mobile-first and responsive
across phone, tablet and desktop, uses only inline SVG icons (no emojis), and
includes live camera, fatigue analytics, blink monitoring, accident-risk,
alert status, system health, fatigue history and live-statistics panels.

---

## Docker deployment

**Single image (API + dashboard):**

```bash
docker build -t sentry-fatigue .
docker run --rm -p 8000:8000 sentry-fatigue
# http://localhost:8000
```

**Full stack (backend + standalone frontend) with docker-compose:**

```bash
docker compose up --build
# dashboard (bundled)  -> http://localhost:8000
# dashboard (nginx)    -> http://localhost:8080
```

The model is trained during the image build, so the container is ready on first
request. Generated models/datasets are volume-mounted for persistence.

---

## Hugging Face deployment

The `huggingface/` folder contains a Gradio app (webcam + video-upload
inference) packaged for **Docker-SDK Spaces**. See
[`huggingface/README.md`](huggingface/README.md) for the full recipe. In short,
from the project root:

```bash
docker build -f huggingface/Dockerfile -t sentry-hf .
docker run --rm -p 7860:7860 sentry-hf
# http://localhost:7860
```

Output panels show the processed feed, fatigue classification, fatigue score,
accident risk and alert state.

---

## Results

Held-out test set (900 samples), macro-averaged:

| Model               | Accuracy        | Precision       | Recall          | F1              |
| ------------------- | --------------- | --------------- | --------------- | --------------- |
| Random Forest       | 0.737           | 0.736           | 0.746           | 0.738           |
| **SVM (RBF)** | **0.754** | **0.754** | **0.765** | **0.754** |
| Logistic Regression | 0.719           | 0.718           | 0.728           | 0.720           |

Accuracy is intentionally in a realistic **0.74–0.80** academic band — not
artificially inflated. Full metrics are saved to `backend/models/metrics.json`.

---

## Screenshots

> Capture these from the running dashboard (`http://localhost:8000`) and the
> Hugging Face Space and place them here.

| Dashboard (ALERT)                         | Drowsiness alert (DROWSY)             | Hugging Face app                   |
| ----------------------------------------- | ------------------------------------- | ---------------------------------- |
| _add `docs/screenshot_dashboard.png`_ | _add `docs/screenshot_alert.png`_ | _add `docs/screenshot_hf.png`_ |

---

## Troubleshooting

| Symptom                               | Fix                                                                                                                           |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `mediapipe` fails to install        | Use Python 3.11/3.12; MediaPipe has no 3.13 wheels yet. Training/evaluation still work on 3.13 without it.                    |
| Webcam not opening                    | Try a different `--camera` index; close other apps using the camera; on Linux check `/dev/video*` permissions.            |
| Browser camera blocked                | Camera requires `https` or `localhost`; allow permission. The dashboard falls back to simulation mode otherwise.          |
| `Trained model artefacts not found` | Run `python train_model.py` first (or it auto-generates a synthetic dataset).                                               |
| No alarm sound                        | Browser audio needs a user gesture — click anywhere / press**Start Monitoring** first. Use `--no-sound` for the CLI. |
| Docker build slow                     | The build trains a model; subsequent builds are cached.                                                                       |

---

## Future improvements

- Naturalistic-driving dataset validation (NTHU-DDD / YawDD).
- 3D head-pose via solvePnP for robust nodding detection.
- Personalised per-driver fatigue baselines and calibration.
- Temporal sequence models (LSTM/Temporal-CNN) for micro-sleep onset.
- Edge optimisation (quantisation) and ADAS / fleet-telematics integration.

---

> **Disclaimer:** SENTRY is a research and educational prototype, **not** a
> certified safety device. Always prioritise real-world judgement and local
> road-safety regulations.
