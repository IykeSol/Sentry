"""Vercel entrypoint: serves the FastAPI app from backend/server.py.

On Vercel the dashboard (frontend/) is served from the CDN; this function
handles /health and /api/*. Face tracking runs in the browser, so only the
lightweight scikit-learn model is needed here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from server import app  # noqa: E402,F401
