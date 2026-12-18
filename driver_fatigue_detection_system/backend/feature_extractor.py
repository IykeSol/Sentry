"""
feature_extractor.py
====================
Real-time facial-landmark feature extraction using MediaPipe FaceMesh.

Given a BGR video frame the :class:`FeatureExtractor` returns the six
physiological signals consumed by the fatigue engine and the ML model:

    eye_aspect_ratio, blink_rate, mouth_ratio, head_tilt,
    eye_closure_duration, face_direction

Temporal signals (blink rate, eye-closure duration) are tracked across frames
using a rolling time window, so the extractor must be reused between frames for
a given driver session.

MediaPipe / OpenCV are imported lazily so the rest of the pipeline (dataset
generation, training, evaluation) runs in minimal environments without them.
"""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from utils import (
    EAR_BLINK_THRESHOLD,
    LEFT_EYE_EAR,
    MOUTH_BOTTOM,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    MOUTH_TOP,
    NOSE_TIP,
    RIGHT_EYE_EAR,
    euclidean,
    get_logger,
)

logger = get_logger("feature_extractor")


def _eye_aspect_ratio(points: list[tuple[float, float]]) -> float:
    """Compute the Eye Aspect Ratio from six ordered eye landmarks.

    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    """
    p1, p2, p3, p4, p5, p6 = points
    vertical = euclidean(p2, p6) + euclidean(p3, p5)
    horizontal = 2.0 * euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def _mouth_aspect_ratio(top, bottom, left, right) -> float:
    """Vertical lip gap normalised by mouth width (yawn indicator)."""
    vertical = euclidean(top, bottom)
    horizontal = euclidean(left, right)
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


class FeatureExtractor:
    """Stateful per-session feature extractor backed by MediaPipe FaceMesh."""

    def __init__(self, window_seconds: float = 30.0) -> None:
        self.window_seconds = window_seconds

        # Lazy-initialised MediaPipe face detector. Supports BOTH the legacy
        # `solutions.face_mesh` API (MediaPipe with `solutions`) and the modern
        # Tasks `FaceLandmarker` API (newer builds / Python 3.13, which dropped
        # `solutions`). Same 478-point FaceMesh topology, so landmark indices
        # are identical for both paths.
        self._mp = None
        self._api: str | None = None        # "legacy" | "tasks"
        self._legacy_mesh = None
        self._landmarker = None

        # Temporal blink tracking.
        self._blink_timestamps: deque[float] = deque()
        self._eye_closed = False
        self._closure_started_at: float | None = None
        self._last_closure_duration = 0.0

        # Smoothing buffers.
        self._ear_buffer: deque[float] = deque(maxlen=5)

    # ------------------------------------------------------------------ #
    #  MediaPipe lifecycle
    # ------------------------------------------------------------------ #
    def _ensure_detector(self):
        """Initialise whichever MediaPipe face API is available (once)."""
        if self._api is not None:
            return
        import mediapipe as mp  # lazy, heavy import

        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            # Legacy Solutions API.
            self._legacy_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._api = "legacy"
        else:
            # Modern Tasks API (no `solutions` module, e.g. on Python 3.13).
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            model_path = self._ensure_task_model()
            options = vision.FaceLandmarkerOptions(
                # Load as bytes: avoids mmap failures on OneDrive / network folders.
                base_options=mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._api = "tasks"
        logger.info("MediaPipe face detector ready (%s API).", self._api)

    @staticmethod
    def _ensure_task_model():
        """Download the Tasks-API face-landmark model on first use (cached)."""
        from utils import CACHE_DIR, MODELS_DIR

        bundled = MODELS_DIR / "face_landmarker.task"
        if bundled.exists():
            return bundled
        model_path = CACHE_DIR / "face_landmarker.task"
        if not model_path.exists():
            import urllib.request

            url = (
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                "face_landmarker/float16/1/face_landmarker.task"
            )
            logger.info("Downloading MediaPipe face-landmark model (~3.7 MB)...")
            model_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, model_path)
            logger.info("Saved face-landmark model -> %s", model_path)
        return model_path

    def _detect(self, rgb):
        """Return the landmark list for the first detected face, or None."""
        if self._api == "legacy":
            rgb.flags.writeable = False
            result = self._legacy_mesh.process(rgb)
            if not result.multi_face_landmarks:
                return None
            return result.multi_face_landmarks[0].landmark
        # Tasks API
        mp = self._mp
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(rgb))
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        return result.face_landmarks[0]

    def close(self) -> None:
        if self._legacy_mesh is not None:
            self._legacy_mesh.close()
            self._legacy_mesh = None
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        self._api = None

    # ------------------------------------------------------------------ #
    #  Core extraction
    # ------------------------------------------------------------------ #
    def extract(self, frame_bgr) -> dict | None:
        """Extract fatigue features from a single BGR frame.

        Returns a feature dict, or ``None`` if no face was detected.
        """
        import cv2  # lazy

        self._ensure_detector()
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        landmarks = self._detect(rgb)
        if landmarks is None:
            return None

        def pt(idx: int) -> tuple[float, float]:
            lm = landmarks[idx]
            return (lm.x * w, lm.y * h)

        # --- Eye aspect ratio (average of both eyes) ---------------------
        left = [pt(i) for i in LEFT_EYE_EAR]
        right = [pt(i) for i in RIGHT_EYE_EAR]
        ear = (_eye_aspect_ratio(left) + _eye_aspect_ratio(right)) / 2.0
        self._ear_buffer.append(ear)
        ear_smooth = float(np.mean(self._ear_buffer))

        # --- Mouth aspect ratio (yawning) --------------------------------
        mar = _mouth_aspect_ratio(
            pt(MOUTH_TOP), pt(MOUTH_BOTTOM), pt(MOUTH_LEFT), pt(MOUTH_RIGHT)
        )

        # --- Head tilt (roll) & gaze direction (yaw) ---------------------
        head_tilt, face_direction = self._estimate_head_pose(landmarks, w, h)

        # --- Temporal signals: blink rate & closure duration ------------
        now = time.time()
        self._update_blink_state(ear_smooth, now)
        blink_rate = self._current_blink_rate(now)
        closure_duration = self._current_closure_duration(now)

        return {
            "eye_aspect_ratio": round(ear_smooth, 4),
            "blink_rate": round(blink_rate, 2),
            "mouth_ratio": round(mar, 4),
            "head_tilt": round(head_tilt, 2),
            "eye_closure_duration": round(closure_duration, 3),
            "face_direction": round(face_direction, 2),
            "_landmarks": landmarks,  # kept for optional overlay drawing
        }

    # ------------------------------------------------------------------ #
    #  Head pose
    # ------------------------------------------------------------------ #
    def _estimate_head_pose(self, landmarks, w: int, h: int) -> tuple[float, float]:
        """Approximate head roll (tilt) and yaw (direction) in degrees.

        Roll is derived from the angle of the inter-ocular line; yaw is derived
        from the horizontal offset of the nose tip relative to the face centre.
        """
        from utils import LEFT_EYE_OUTER, RIGHT_EYE_OUTER, LEFT_FACE, RIGHT_FACE

        le = landmarks[LEFT_EYE_OUTER]
        re = landmarks[RIGHT_EYE_OUTER]
        roll = math.degrees(math.atan2((re.y - le.y) * h, (re.x - le.x) * w))
        head_tilt = abs(roll)

        nose = landmarks[NOSE_TIP]
        lf = landmarks[LEFT_FACE]
        rf = landmarks[RIGHT_FACE]
        face_centre_x = (lf.x + rf.x) / 2.0
        face_width = abs(rf.x - lf.x) or 1e-6
        # Normalised horizontal offset -> approximate yaw degrees.
        yaw = ((nose.x - face_centre_x) / face_width) * 90.0
        face_direction = abs(yaw)
        return head_tilt, face_direction

    # ------------------------------------------------------------------ #
    #  Temporal blink / closure tracking
    # ------------------------------------------------------------------ #
    def _update_blink_state(self, ear: float, now: float) -> None:
        closed = ear < EAR_BLINK_THRESHOLD
        if closed and not self._eye_closed:
            # Eye just closed.
            self._eye_closed = True
            self._closure_started_at = now
        elif not closed and self._eye_closed:
            # Eye just re-opened -> count as a completed blink.
            self._eye_closed = False
            if self._closure_started_at is not None:
                self._last_closure_duration = now - self._closure_started_at
            self._blink_timestamps.append(now)
            self._closure_started_at = None

        # Drop blink events outside the rolling window.
        cutoff = now - self.window_seconds
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()

    def _current_blink_rate(self, now: float) -> float:
        """Blinks per minute over the rolling window."""
        if not self._blink_timestamps:
            return 0.0
        elapsed = max(now - self._blink_timestamps[0], 1.0)
        return len(self._blink_timestamps) * (60.0 / elapsed)

    def _current_closure_duration(self, now: float) -> float:
        """Current sustained eye-closure duration (seconds)."""
        if self._eye_closed and self._closure_started_at is not None:
            return now - self._closure_started_at
        return 0.0


__all__ = ["FeatureExtractor"]
