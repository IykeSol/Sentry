# =============================================================================
# Hugging Face Spaces — Docker SDK image for the SENTRY Gradio app.
#
# IMPORTANT: build context must be the PROJECT ROOT (the folder that contains
# both `backend/` and `huggingface/`), because the image bundles the backend
# pipeline used for inference.
#
# When deploying to a Space, copy this file to the Space repo root as
# `Dockerfile` (see huggingface/README.md for the exact recipe).
# =============================================================================
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    PYTHONPATH=/app/backend

# System libraries required by OpenCV / MediaPipe / video I/O.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (Hugging Face Spaces convention).
RUN useradd -m -u 1000 user
WORKDIR /app

# Python dependencies first (better layer caching).
COPY huggingface/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Application code.
COPY backend/ /app/backend/
COPY huggingface/ /app/huggingface/

# Pre-train the model at build time so the first request is instant.
# (app.py also bootstraps a model on startup if this is skipped.)
RUN python /app/backend/data_collection.py --synthetic 4500 \
    && python /app/backend/train_model.py

RUN chown -R user:user /app
USER user

EXPOSE 7860
CMD ["python", "/app/huggingface/app.py"]
