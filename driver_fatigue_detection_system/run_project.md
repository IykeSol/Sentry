# Run the Project — Exact Commands

This guide lists copy-paste commands for every stage of SENTRY, on
Windows (PowerShell) and macOS/Linux (bash).

---

## 0. Prerequisites

- Python **3.11** or **3.12** for the full system (webcam + MediaPipe).
- Python **3.13** is fine for dataset generation, training and evaluation
  (MediaPipe wheels are not yet published for 3.13).
- A webcam for live detection.
- Optional: Docker / Docker Compose.

---

## 1. Virtual environment

**Windows (PowerShell)**
```powershell
cd driver_fatigue_detection_system
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux (bash)**
```bash
cd driver_fatigue_detection_system
python3 -m venv .venv
source .venv/bin/activate
```

---

## 2. Install dependencies

**Full install (all features):**
```bash
pip install -r backend/requirements.txt
```

**Minimal install (data + train + evaluate only; works on Python 3.13):**
```bash
pip install numpy pandas scikit-learn joblib
```

---

## 3. Generate the dataset

**Synthetic (reproducible, no camera needed):**
```bash
cd backend
python data_collection.py --synthetic 4500
```

**From the webcam (auto-labelled; optional manual override keys a/t/d/0):**
```bash
python data_collection.py --webcam --seconds 120
# append more later:
python data_collection.py --webcam --seconds 120 --append
```

Output: `backend/dataset/fatigue_dataset.csv`

---

## 4. Train the models

```bash
# from backend/
python train_model.py
```

Trains and compares RandomForest, SVM and LogisticRegression, then saves the
best model:

```
backend/models/fatigue_model.joblib
backend/models/scaler.joblib
backend/models/label_encoder.joblib
backend/models/metrics.json
```

---

## 5. Evaluate

```bash
python evaluate.py            # text metrics + confusion matrix
python evaluate.py --plot     # also saves models/confusion_matrix.png
```

Reports Accuracy, Precision, Recall, F1 and the confusion matrix.

---

## 6. Live inference (webcam)

```bash
python live_detection.py
python live_detection.py --camera 1     # choose camera
python live_detection.py --no-sound     # silence the alarm
```

On-screen overlay: Driver Status, Fatigue Score, Accident Risk, Confidence.
Press **q** to quit.

---

## 7. Run the dashboard with the API (real ML inference)

```bash
# from the project root
pip install fastapi "uvicorn[standard]" pydantic
uvicorn server:app --app-dir backend --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**.

> You can also just open `frontend/index.html` in a browser — it runs in
> self-contained local mode and upgrades to the API automatically when reachable.

---

## 8. Docker deployment

**Single image (API + dashboard):**
```bash
# from the project root
docker build -t sentry-fatigue .
docker run --rm -p 8000:8000 sentry-fatigue
# http://localhost:8000
```

**Full stack (backend + nginx frontend):**
```bash
docker compose up --build
# bundled dashboard -> http://localhost:8000
# nginx dashboard   -> http://localhost:8080
docker compose down
```

---

## 9. Hugging Face deployment (Gradio, Docker SDK)

**Local test (from the project root):**
```bash
docker build -f huggingface/Dockerfile -t sentry-hf .
docker run --rm -p 7860:7860 sentry-hf
# http://localhost:7860
```

**Deploy to a Space:**
```bash
huggingface-cli login
huggingface-cli repo create sentry-fatigue --type space --space_sdk docker
git clone https://huggingface.co/spaces/<user>/sentry-fatigue space
cp -r backend huggingface space/
cp huggingface/Dockerfile space/Dockerfile
cp huggingface/README.md  space/README.md
cd space && git add . && git commit -m "Deploy SENTRY" && git push
```

See `huggingface/README.md` for details.

---

## 10. One-shot pipeline (fresh machine)

```bash
cd backend
pip install numpy pandas scikit-learn joblib
python data_collection.py --synthetic 4500
python train_model.py
python evaluate.py
```

That produces a trained model and printed metrics in under a minute.
