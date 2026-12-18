/* ============================================================================
   SENTRY — in-browser face tracking (MediaPipe Tasks Vision, WebAssembly)

   A JavaScript port of backend/feature_extractor.py. It runs the MediaPipe
   FaceLandmarker on the webcam frame inside the browser and turns the 478
   landmarks into the same six features the model was trained on:

     eye_aspect_ratio, blink_rate, mouth_ratio, head_tilt,
     eye_closure_duration, face_direction

   Only those six numbers are sent to POST /api/predict, so the server never
   needs OpenCV or MediaPipe (this is what makes serverless hosting work).
   ========================================================================== */
"use strict";

window.BrowserFace = (() => {
  const VISION_VERSION = "0.10.14";
  const VISION_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VISION_VERSION}`;
  const MODEL_URL =
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

  // Landmark indices — kept in sync with backend/utils.py.
  const LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144];
  const RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380];
  const MOUTH_LEFT = 61, MOUTH_RIGHT = 291, MOUTH_TOP = 13, MOUTH_BOTTOM = 14;
  const NOSE_TIP = 1, LEFT_FACE = 234, RIGHT_FACE = 454;
  const LEFT_EYE_OUTER = 33, RIGHT_EYE_OUTER = 263;
  const EAR_BLINK_THRESHOLD = 0.20;
  const WINDOW_SECONDS = 30;

  let landmarker = null;
  let loading = null;

  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

  function earOf(pts) {
    const [p1, p2, p3, p4, p5, p6] = pts;
    const h = 2 * dist(p1, p4);
    return h === 0 ? 0 : (dist(p2, p6) + dist(p3, p5)) / h;
  }

  /** Load the WASM runtime + face model once. Resolves to true when ready. */
  function init() {
    if (landmarker) return Promise.resolve(true);
    if (loading) return loading;
    loading = (async () => {
      const vision = await import(`${VISION_URL}/vision_bundle.mjs`);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${VISION_URL}/wasm`);
      const opts = (delegate) => ({
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: "VIDEO",
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      try {
        landmarker = await vision.FaceLandmarker.createFromOptions(fileset, opts("GPU"));
      } catch (_) {
        landmarker = await vision.FaceLandmarker.createFromOptions(fileset, opts("CPU"));
      }
      return true;
    })().catch((err) => {
      console.warn("[SENTRY] Browser face tracking unavailable:", err);
      loading = null;
      return false;
    });
    return loading;
  }

  /** Stateful per-session extractor (blink + closure timing). */
  class Extractor {
    constructor() { this.reset(); }

    reset() {
      this.blinks = [];          // timestamps (s) of completed blinks
      this.eyeClosed = false;
      this.closureStart = null;
      this.earBuf = [];
      this.lastVideoTime = -1;
    }

    /** Returns a feature object, null (no face) or undefined (no new frame). */
    extract(video, nowMs) {
      if (!landmarker || !video || !video.videoWidth) return undefined;
      if (video.currentTime === this.lastVideoTime) return undefined;
      this.lastVideoTime = video.currentTime;

      const res = landmarker.detectForVideo(video, nowMs);
      const lm = res && res.faceLandmarks && res.faceLandmarks[0];
      if (!lm) return null;

      const w = video.videoWidth, h = video.videoHeight;
      const pt = (i) => [lm[i].x * w, lm[i].y * h];

      // Eye aspect ratio (mean of both eyes, 5-frame smoothing).
      const ear = (earOf(LEFT_EYE_EAR.map(pt)) + earOf(RIGHT_EYE_EAR.map(pt))) / 2;
      this.earBuf.push(ear);
      if (this.earBuf.length > 5) this.earBuf.shift();
      const earSmooth = this.earBuf.reduce((a, b) => a + b, 0) / this.earBuf.length;

      // Mouth aspect ratio (yawn indicator).
      const mw = dist(pt(MOUTH_LEFT), pt(MOUTH_RIGHT));
      const mar = mw === 0 ? 0 : dist(pt(MOUTH_TOP), pt(MOUTH_BOTTOM)) / mw;

      // Head roll (tilt) and yaw (direction).
      const le = lm[LEFT_EYE_OUTER], re = lm[RIGHT_EYE_OUTER];
      const roll = Math.atan2((re.y - le.y) * h, (re.x - le.x) * w) * 180 / Math.PI;
      const lf = lm[LEFT_FACE], rf = lm[RIGHT_FACE];
      const faceW = Math.abs(rf.x - lf.x) || 1e-6;
      const yaw = ((lm[NOSE_TIP].x - (lf.x + rf.x) / 2) / faceW) * 90;

      // Blink + closure timing.
      const now = nowMs / 1000;
      const closed = earSmooth < EAR_BLINK_THRESHOLD;
      if (closed && !this.eyeClosed) {
        this.eyeClosed = true;
        this.closureStart = now;
      } else if (!closed && this.eyeClosed) {
        this.eyeClosed = false;
        this.blinks.push(now);
        this.closureStart = null;
      }
      while (this.blinks.length && this.blinks[0] < now - WINDOW_SECONDS) this.blinks.shift();
      const blinkRate = this.blinks.length
        ? this.blinks.length * (60 / Math.max(now - this.blinks[0], 1))
        : 0;
      const closure = this.eyeClosed && this.closureStart !== null ? now - this.closureStart : 0;

      return {
        eye_aspect_ratio: earSmooth,
        blink_rate: blinkRate,
        mouth_ratio: mar,
        head_tilt: Math.abs(roll),
        eye_closure_duration: closure,
        face_direction: Math.abs(yaw),
        _landmarks: lm.map((p) => ({ x: p.x, y: p.y })),
      };
    }
  }

  return { init, Extractor, isReady: () => !!landmarker };
})();
