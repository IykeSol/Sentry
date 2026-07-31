---
title: SENTRY Driver Fatigue Intelligence
emoji: 🚦
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Real-time AI driver fatigue detection & accident-risk prediction
---

# SENTRY · Driver Fatigue Intelligence (Hugging Face Space)

Real-time **driver fatigue detection** and **accident-risk prediction** built on
MediaPipe facial-landmark analytics and a scikit-learn classifier trained on
physiological eye/mouth/head signals.

The Space exposes two modes:

| Mode | Description |
| --- | --- |
| **Live Webcam** | Streams the browser camera and classifies the driver state frame-by-frame. |
| **Video Upload** | Analyses uploaded driver footage and returns an annotated clip plus an aggregated verdict. |

Each mode reports the **driver state** (ALERT / TIRED / DROWSY), a **fatigue
score**, the predicted **accident risk** (LOW / MEDIUM / HIGH) and the model's
**confidence**.

---

## How it works

```
webcam / video frame
        │
        ▼
MediaPipe FaceMesh ──► feature_extractor.py ──► 6 physiological signals
        │                                          (EAR, blink rate, MAR,
        │                                           head tilt, eye closure, gaze)
        ▼
scikit-learn model (SVM/RandomForest)  ──► driver state + confidence
        │
fatigue_engine.py ──► fatigue score (0–100) + accident-risk band
```

A model is bundled in the image (trained at build time). If it is missing, the
app trains one from a synthetic dataset on first launch, so the Space is always
functional.

---

## Deploying this Space

This image **bundles the backend pipeline**, so its Docker build context must be
the project root (the folder containing both `backend/` and `huggingface/`).

```bash
# 1. Create a Docker Space (sdk: docker)
huggingface-cli repo create sentry-fatigue --type space --space_sdk docker

# 2. Assemble the Space contents from the project root
git clone https://huggingface.co/spaces/<user>/sentry-fatigue space
cp -r backend huggingface space/
cp huggingface/Dockerfile space/Dockerfile     # HF reads ./Dockerfile
cp huggingface/README.md  space/README.md       # this file (with the YAML header)

# 3. Push
cd space
git add . && git commit -m "Deploy SENTRY fatigue Space" && git push
```

The Space will build the image, pre-train the model and serve the Gradio app on
port `7860`.

---

## Local test (Docker)

From the **project root**:

```bash
docker build -f huggingface/Dockerfile -t sentry-hf .
docker run --rm -p 7860:7860 sentry-hf
# open http://localhost:7860
```

> Webcam access requires `https` or `localhost`; uploaded-video mode works
> everywhere.

---

## Notes

* Target accuracy is an academically realistic **0.74–0.80** — performance is not
  artificially inflated.
* This is a research/educational prototype, **not** a certified safety device.
