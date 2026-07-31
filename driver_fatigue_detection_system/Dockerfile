# =============================================================================
# Root Dockerfile — local / self-hosted deployment.
#
# Builds the FastAPI inference service (backend/server.py) which serves both the
# REST API (/api/predict, /api/metrics, /health) and the static dashboard.
#
#   docker build -t sentry-fatigue .
#   docker run --rm -p 8000:8000 sentry-fatigue   ->  http://localhost:8000
#
# The image trains a model at build time so it is fully self-contained.
# (OpenCV/MediaPipe webcam scripts run on the host — see run_project.md.)
# =============================================================================
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/backend

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Lean server + ML stack (sufficient for real model-backed inference).
RUN pip install --no-cache-dir \
        "numpy>=1.26,<2.3" "pandas>=2.1" "scikit-learn>=1.3" "joblib>=1.3" \
        "fastapi>=0.110" "uvicorn[standard]>=0.27" "pydantic>=2.5"

COPY backend/ /app/backend/
COPY frontend/ /app/frontend/

# Train the model during the build so the container is ready on first request.
RUN python /app/backend/data_collection.py --synthetic 4500 \
    && python /app/backend/train_model.py

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=4s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "/app/backend"]
