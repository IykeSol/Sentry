/* ============================================================================
   SENTRY — Driver Fatigue Intelligence (frontend controller)

   Responsibilities
   ----------------
   • Manage the webcam feed (getUserMedia) and a live landmark overlay.
   • Drive a realistic fatigue-telemetry engine that produces the six
     physiological signals consumed by the model.
   • Score those signals locally (mirroring backend/fatigue_engine.py) AND,
     when the FastAPI backend is reachable, upgrade to genuine model-backed
     classification via POST /api/predict.
   • Render gauges, metric bars, the risk needle, the alert system, the
     fatigue-history chart and live session statistics.

   No frameworks, no build step — pure vanilla JS.
   ========================================================================== */
"use strict";

/* ----------------------------------------------------- Scoring config ----
   Kept in sync with backend/fatigue_engine.py so local and server scoring
   agree on the interpretable fatigue score. */
const ENVELOPES = {
  eye_aspect_ratio: [0.32, 0.12],
  blink_rate: [16.0, 35.0],
  mouth_ratio: [0.30, 1.10],
  head_tilt: [1.0, 20.0],
  eye_closure_duration: [0.05, 1.6],
  face_direction: [2.0, 25.0],
};
const WEIGHTS = {
  eye_closure_duration: 0.28,
  eye_aspect_ratio: 0.22,
  mouth_ratio: 0.18,
  blink_rate: 0.12,
  head_tilt: 0.12,
  face_direction: 0.08,
};
const SCORE_TIRED = 40, SCORE_DROWSY = 68;
// Real-camera yawn detection (mouth aspect ratio, with hysteresis).
const YAWN_ON = 0.55, YAWN_OFF = 0.40;
const RISK_MEDIUM = 45, RISK_HIGH = 70;

// Display ranges for metric bars when driven by REAL MediaPipe features
// (these land on a different scale than the synthetic simulator values).
const REAL_RANGES = {
  eye_aspect_ratio: [0.12, 0.32],   // lower = more closed = worse
  blink_rate: [6, 30],
  mouth_ratio: [0.0, 0.60],         // real yawns are small ratios
  head_tilt: [2, 28],
  eye_closure_duration: [0.0, 1.2],
  face_direction: [2, 28],
};

const clamp = (v, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, v));

function normalise(name, value) {
  const [best, worst] = ENVELOPES[name];
  if (name === "blink_rate") {
    const dev = Math.abs(value - 16.0);
    return clamp(dev / (worst - best), 0, 1);
  }
  const span = worst - best;
  return span === 0 ? 0 : clamp((value - best) / span, 0, 1);
}

function scoreFeatures(f) {
  let total = 0;
  const contrib = {};
  for (const name in WEIGHTS) {
    const c = normalise(name, f[name]);
    contrib[name] = c;
    total += WEIGHTS[name] * c;
  }
  return { score: clamp(total * 100, 0, 100), contrib };
}
const stateOf = (s) => (s >= SCORE_DROWSY ? "DROWSY" : s >= SCORE_TIRED ? "TIRED" : "ALERT");
const riskOf = (s, st) =>
  st === "DROWSY" || s >= RISK_HIGH ? "HIGH" : st === "TIRED" || s >= RISK_MEDIUM ? "MEDIUM" : "LOW";

/* --------------------------------------------------- Telemetry engine ----
   Models a latent "drowsiness" level d∈[0,1] that random-walks slowly and can
   be pushed up by the "Simulate Fatigue" control, then derives realistic
   physiological signals from it (with discrete blink and yawn events). */
class FatigueTelemetry {
  constructor() { this.reset(); }
  reset() {
    this.d = 0.08;
    this.target = 0.12;
    this.demoBoost = 0;
    this.eyeClosed = false;
    this.closureStart = 0;
    this.lastClosure = 0.1;
    this.blinkTimes = [];
    this.totalBlinks = 0;
    this.totalYawns = 0;
    this.yawning = false;
    this.t = 0;
  }
  induceFatigue() { this.demoBoost = 1; this.target = 0.92; }
  tick(dt) {
    this.t += dt;
    // Slow drift of the latent target with gentle mean reversion.
    if (this.demoBoost > 0) {
      this.demoBoost = Math.max(0, this.demoBoost - dt / 14); // ~14 s ramp/hold
      if (this.demoBoost === 0) this.target = 0.12;
    } else {
      this.target += (Math.random() - 0.5) * 0.06;
      this.target += (0.18 - this.target) * 0.01; // revert toward mild alertness
      this.target = clamp(this.target, 0.02, 0.85);
    }
    this.d += (this.target - this.d) * clamp(dt * 0.8, 0, 1);
    this.d = clamp(this.d, 0, 1);
    const d = this.d, now = this.t;

    // --- Derive signals ------------------------------------------------
    const noise = (a) => (Math.random() - 0.5) * a;
    const ear = clamp(0.30 - 0.13 * d + noise(0.015), 0.08, 0.34);
    let blink = 16 + 20 * d - 28 * Math.max(0, d - 0.62) + noise(2);
    blink = clamp(blink, 3, 38);
    // Yawn likelihood grows with fatigue.
    const baseMar = 0.34 + 0.30 * d;
    const yawnSpike = Math.random() < (0.004 + 0.02 * d) ? 0.5 + 0.4 * Math.random() : 0;
    const mar = clamp(baseMar + yawnSpike + noise(0.04), 0.12, 1.5);
    const tilt = clamp(3 + 12 * d + noise(2.2), 0, 32);
    const gaze = clamp(4 + 11 * d + noise(3), 0, 38);

    // --- Discrete blink / closure modelling ---------------------------
    const closeProb = 0.05 + 0.10 * d + (d > 0.65 ? 0.25 : 0);
    if (!this.eyeClosed && Math.random() < closeProb) {
      this.eyeClosed = true; this.closureStart = now;
    } else if (this.eyeClosed) {
      const dur = now - this.closureStart;
      const reopenProb = d > 0.65 ? 0.10 : 0.55; // micro-sleeps stay closed
      if (Math.random() < reopenProb && dur > 0.12) {
        this.eyeClosed = false; this.lastClosure = dur;
        this.totalBlinks++; this.blinkTimes.push(now);
      }
    }
    this.blinkTimes = this.blinkTimes.filter((tt) => now - tt < 60);
    const closure = this.eyeClosed ? now - this.closureStart : this.lastClosure;

    // --- Yawn event edge detection ------------------------------------
    if (!this.yawning && mar > 0.62) { this.yawning = true; this.totalYawns++; }
    else if (this.yawning && mar < 0.5) this.yawning = false;

    const blinkRate = this.blinkTimes.length
      ? this.blinkTimes.length * (60 / Math.max(now - this.blinkTimes[0], 5))
      : blink;

    return {
      eye_aspect_ratio: ear,
      blink_rate: clamp(blinkRate, 3, 40),
      mouth_ratio: mar,
      head_tilt: tilt,
      eye_closure_duration: closure,
      face_direction: gaze,
      _eyeClosed: this.eyeClosed,
      _yawning: this.yawning,
      _totalBlinks: this.totalBlinks,
      _totalYawns: this.totalYawns,
    };
  }
}

/* ----------------------------------------------------------- Alarm -------- */
class Alarm {
  constructor() { this.ctx = null; this.enabled = true; this.lastAt = 0; }
  ensure() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
  }
  fire(continuous) {
    if (!this.enabled) return;
    const now = performance.now();
    if (now - this.lastAt < (continuous ? 3500 : 8000)) return;
    this.lastAt = now;
    this.ensure();
    if (!this.ctx) return;
    if (this.ctx.state === "suspended") this.ctx.resume();
    const beeps = continuous ? [0, 0.32, 0.64] : [0];
    beeps.forEach((offset) => {
      const o = this.ctx.createOscillator();
      const g = this.ctx.createGain();
      o.type = "square";
      o.frequency.value = continuous ? 1040 : 720;
      g.gain.value = 0.0001;
      o.connect(g); g.connect(this.ctx.destination);
      const t0 = this.ctx.currentTime + offset;
      g.gain.exponentialRampToValueAtTime(0.18, t0 + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.26);
      o.start(t0); o.stop(t0 + 0.28);
    });
  }
}

/* ----------------------------------------------------------- App ---------- */
const App = {
  els: {},
  telemetry: new FatigueTelemetry(),
  alarm: new Alarm(),
  stream: null,
  running: false,
  raf: null,
  lastTs: 0,
  fpsEMA: 0,
  // smoothing + accumulators
  smoothScore: 0,
  history: [],          // {score, yawn}
  yawnMarks: [],
  peak: 0,
  sumScore: 0,
  nScore: 0,
  alertsFired: 0,
  sessionStart: 0,
  // backend
  backend: { available: false, base: "", busy: false, lastState: null, lastConf: null, lastAt: 0 },
  // real webcam ML inference (frames -> backend MediaPipe + model)
  frameCapable: false,
  realFrame: { active: false, busy: false, result: null, lastAt: 0, latency: 40 },
  // in-browser MediaPipe (preferred: only six numbers go to the server)
  browserFace: null,
  realAccum: { blinks: 0, yawns: 0, prevClosed: false, prevYawn: false },
  captureTimer: null,
  _capCanvas: null,

  init() {
    this.cache();
    this.bind();
    this.startClock();
    this.probeBackend();
    this.drawHistory();           // empty baseline
    this.els.fpsTag.textContent = "0 FPS";
  },

  cache() {
    const id = (x) => document.getElementById(x);
    this.els = {
      video: id("video"), overlay: id("overlay"), cameraWrap: id("cameraWrap"),
      placeholder: id("placeholder"),
      startBtn: id("startBtn"), stopBtn: id("stopBtn"), demoBtn: id("demoBtn"), soundBtn: id("soundBtn"),
      stateChip: id("stateChip"), stateChipText: id("stateChipText"),
      confValue: id("confValue"), faceTag: id("faceTag"), latencyTag: id("latencyTag"), fpsTag: id("fpsTag"),
      gaugeFill: id("gaugeFill"), gaugeValue: id("gaugeValue"),
      riskValue: id("riskValue"), riskNeedle: id("riskNeedle"),
      alertBox: id("alertBox"), alertIcon: id("alertIcon"), alertTitle: id("alertTitle"),
      alertMsg: id("alertMsg"), alertClock: id("alertClock"),
      earVal: id("earVal"), earBar: id("earBar"),
      marVal: id("marVal"), marBar: id("marBar"),
      tiltVal: id("tiltVal"), tiltBar: id("tiltBar"),
      closureVal: id("closureVal"), closureBar: id("closureBar"),
      gazeVal: id("gazeVal"), gazeBar: id("gazeBar"),
      blinkRate: id("blinkRate"), eyeState: id("eyeState"), eyeIcon: id("eyeIcon"), eyeStateLabel: id("eyeStateLabel"),
      historyChart: id("historyChart"),
      statDuration: id("statDuration"), statBlinks: id("statBlinks"), statYawns: id("statYawns"),
      statPeak: id("statPeak"), statAvg: id("statAvg"), statAlerts: id("statAlerts"),
      systemPill: id("systemPill"), systemPillText: id("systemPillText"),
      cameraHealth: id("cameraHealth"), pipelineHealth: id("pipelineHealth"),
      inferenceHealth: id("inferenceHealth"),
      clock: id("clock"), backendBadge: id("backendBadge"),
    };
    this.gaugeCirc = 2 * Math.PI * 40; // r=40
  },

  bind() {
    this.els.startBtn.onclick = () => this.start();
    this.els.stopBtn.onclick = () => this.stop();
    this.els.demoBtn.onclick = () => {
      this.telemetry.induceFatigue();
      this.alarm.ensure();
      if (!this.running) this.start();
    };
    this.els.soundBtn.onclick = () => {
      this.alarm.enabled = !this.alarm.enabled;
      this.els.soundBtn.setAttribute("aria-pressed", String(this.alarm.enabled));
      this.els.soundBtn.lastChild.textContent = this.alarm.enabled ? " Alarm On" : " Alarm Off";
    };
    window.addEventListener("resize", () => this.drawHistory());
  },

  async probeBackend() {
    try {
      const res = await fetch("/health", { method: "GET" });
      if (res.ok) {
        const data = await res.json();
        if (data.model_ready) {
          this.backend.available = true;
          this.frameCapable = !!data.frame_inference;
          this.els.backendBadge.textContent = "Live webcam ML — MediaPipe + trained model";
          this.setHealth(this.els.inferenceHealth, true, "ML Model · Live");
          // Pre-load the in-browser face tracker so Start is instant.
          if (window.BrowserFace) window.BrowserFace.init();
          return;
        }
      }
    } catch (_) { /* static / offline — fall back to local engine */ }
    this.els.backendBadge.textContent = "Local inference engine";
    this.setHealth(this.els.inferenceHealth, true, "ML Engine · Local");
  },

  /* ---------------------------------------------------------- Camera ----- */
  async start() {
    if (this.running) return;
    this.alarm.ensure();
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      this.els.video.srcObject = this.stream;
      await this.els.video.play();
      this.els.placeholder.style.display = "none";
      this.setHealth(this.els.cameraHealth, true, "Streaming");
      this.els.faceTag.textContent = "FACE: LOCKED";
    } catch (err) {
      // Camera denied/unavailable — continue in simulation-only mode.
      this.els.placeholder.querySelector("strong").textContent = "Simulation mode";
      this.els.placeholder.querySelector("span").textContent =
        "Camera unavailable — running synthetic telemetry";
      this.setHealth(this.els.cameraHealth, false, "Simulated");
      this.els.faceTag.textContent = "FACE: SIM";
    }
    this.running = true;
    this.sessionStart = performance.now();
    this.telemetry.reset();
    this.history = []; this.yawnMarks = []; this.peak = 0; this.sumScore = 0;
    this.nScore = 0; this.alertsFired = 0;
    this.els.startBtn.disabled = true;
    this.els.stopBtn.disabled = false;
    this.els.systemPill.classList.add("live");
    this.els.systemPillText.textContent = "Monitoring Active";
    this.setHealth(this.els.pipelineHealth, true, "Running");

    // Real webcam ML: stream frames to the backend for MediaPipe + model.
    this.realFrame = { active: false, busy: false, result: null, lastAt: 0, latency: 40,
                       mode: null, feat: null, sentAt: 0 };
    this.realAccum = { blinks: 0, yawns: 0, prevClosed: false, prevYawn: false };
    if (this.backend.available && this.stream) {
      this.realFrame.active = true;
      const rf = this.realFrame;
      const ready = window.BrowserFace ? window.BrowserFace.init() : Promise.resolve(false);
      ready.then((ok) => {
        if (rf !== this.realFrame || !rf.active) return;
        if (ok) {
          rf.mode = "browser";
          this.browserFace = new window.BrowserFace.Extractor();
        } else if (this.frameCapable) {
          rf.mode = "server";
          this.startFrameCapture();
        } else {
          rf.active = false;   // no face tracker available -> simulation
        }
      });
    }

    this.resizeOverlay();
    this.lastTs = performance.now();
    this.loop();
  },

  stop() {
    this.running = false;
    if (this.raf) cancelAnimationFrame(this.raf);
    if (this.captureTimer) { clearInterval(this.captureTimer); this.captureTimer = null; }
    this.realFrame.active = false;
    this.browserFace = null;
    if (this.stream) { this.stream.getTracks().forEach((t) => t.stop()); this.stream = null; }
    this.els.video.srcObject = null;
    this.els.placeholder.style.display = "flex";
    this.els.startBtn.disabled = false;
    this.els.stopBtn.disabled = true;
    this.els.systemPill.classList.remove("live");
    this.els.systemPillText.textContent = "System Idle";
    this.els.cameraWrap.classList.remove("danger");
    this.setHealth(this.els.cameraHealth, false, "Offline");
    this.setHealth(this.els.pipelineHealth, true, "Ready");
    this.els.faceTag.textContent = "FACE: --";
    this.clearOverlay();
  },

  /* ---------------------------------------------------------- Main loop -- */
  loop() {
    if (!this.running) return;
    const now = performance.now();
    let dt = (now - this.lastTs) / 1000;
    this.lastTs = now;
    dt = Math.min(dt, 0.2);

    const fps = dt > 0 ? 1 / dt : 60;
    this.fpsEMA = this.fpsEMA ? this.fpsEMA * 0.9 + fps * 0.1 : fps;
    this.els.fpsTag.textContent = `${Math.round(this.fpsEMA)} FPS`;

    const rf = this.realFrame;
    if (rf.active && rf.mode === "browser") this.browserTick(now);
    const faceLocked = rf.active && rf.result && rf.result.status &&
                       rf.result.status !== "NO_FACE" && (now - rf.lastAt) < 2500;

    let f, sScore, state, confidence, real;

    if (faceLocked) {
      // ---- REAL face analysis: MediaPipe + your trained model (backend) ----
      real = true;
      const r = rf.result;
      f = Object.assign({}, rf.feat || r.features);
      f._eyeClosed = (f.eye_aspect_ratio < 0.20) || (f.eye_closure_duration > 0.5);
      this.updateRealAccumulators(f);
      f._yawning = this.realAccum.prevYawn;
      f._totalBlinks = this.realAccum.blinks;
      f._totalYawns = this.realAccum.yawns;
      this.smoothScore += (r.fatigue_score - this.smoothScore) * clamp(dt * 5, 0, 1);
      sScore = this.smoothScore;
      state = r.status;
      confidence = r.confidence;
      this.els.faceTag.textContent = "FACE: LOCKED";
      this.els.latencyTag.textContent = `${Math.round(rf.latency || 40)} ms`;
    } else if (rf.active) {
      // ---- Real mode, but no face in frame -> standby (do NOT simulate) ----
      real = true;
      this.smoothScore += (0 - this.smoothScore) * clamp(dt * 2, 0, 1);
      sScore = this.smoothScore;
      f = { eye_aspect_ratio: 0.30, blink_rate: 0, mouth_ratio: 0.02, head_tilt: 0,
            eye_closure_duration: 0, face_direction: 0, _eyeClosed: false, _yawning: false,
            _totalBlinks: this.realAccum.blinks, _totalYawns: this.realAccum.yawns };
      state = "ALERT";
      confidence = 0;
      this.els.faceTag.textContent =
        (rf.result && rf.result.status === "NO_FACE") ? "FACE: NONE" : "FACE: SEEK";
      this.els.latencyTag.textContent = `${Math.round(rf.latency || 40)} ms`;
    } else {
      // ---- Simulation fallback (no backend / static hosting) ----
      real = false;
      f = this.telemetry.tick(dt);
      const sc = scoreFeatures(f);
      this.maybeQueryBackend(f, now);
      const useModel = this.backend.available && this.backend.lastState &&
                       now - this.backend.lastAt < 4000;
      // When the model answered, drive the gauge from its score so the gauge,
      // state badge and risk band always agree.
      const target = useModel && typeof this.backend.lastScore === "number"
        ? this.backend.lastScore : sc.score;
      this.smoothScore += (target - this.smoothScore) * clamp(dt * 4, 0, 1);
      sScore = this.smoothScore;
      state = stateOf(sScore);
      confidence = clamp(0.72 + sc.contrib.eye_closure_duration * 0.2 + (Math.random() - 0.5) * 0.04, 0.55, 0.95);
      if (useModel) {
        state = this.backend.lastState;
        confidence = this.backend.lastConf;
      }
      this.els.latencyTag.textContent = `${(8 + Math.random() * 8).toFixed(0)} ms`;
    }

    const risk = riskOf(sScore, state);
    this.render(f, sScore, state, risk, confidence, real);
    this.updateStats(sScore, f);
    this.handleAlert(sScore, state, risk);
    this.drawOverlay(f);

    // History sampling ~5 Hz.
    if (!this._lastHist || now - this._lastHist > 200) {
      this._lastHist = now;
      this.history.push({ score: sScore, yawn: !!f._yawning });
      if (this.history.length > 300) this.history.shift();
      this.drawHistory();
    }

    this.raf = requestAnimationFrame(() => this.loop());
  },

  /* In-browser MediaPipe: extract features every video frame (accurate blink
     timing), send the six numbers to the model a few times per second. */
  browserTick(now) {
    const rf = this.realFrame;
    if (!this.browserFace) return;
    let feat;
    try { feat = this.browserFace.extract(this.els.video, now); } catch (_) { return; }
    if (feat === undefined) return;          // no new video frame
    if (feat === null) {                     // no face in view
      rf.feat = null;
      rf.result = { status: "NO_FACE" };
      rf.lastAt = now;
      return;
    }
    rf.feat = feat;
    if (rf.busy || now - rf.sentAt < 300) return;
    rf.busy = true;
    rf.sentAt = now;
    const payload = {};
    for (const k of ["eye_aspect_ratio", "blink_rate", "mouth_ratio", "head_tilt",
                     "eye_closure_duration", "face_direction"]) payload[k] = feat[k];
    const t0 = performance.now();
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), 4000);
    fetch("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload), signal: ctrl.signal,
    })
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((d) => {
        if (!rf.feat) return;                // face left while request was in flight
        rf.result = d; rf.lastAt = performance.now(); rf.latency = performance.now() - t0;
      })
      .catch(() => {})
      .finally(() => { clearTimeout(to); rf.busy = false; });
  },

  startFrameCapture() {
    if (!this._capCanvas) this._capCanvas = document.createElement("canvas");
    if (this.captureTimer) clearInterval(this.captureTimer);
    this.captureTimer = setInterval(() => this.captureAndSend(), 450);
  },

  captureAndSend() {
    const rf = this.realFrame;
    const v = this.els.video;
    if (!this.running || !rf.active || rf.busy) return;
    if (!v || !v.videoWidth) return;
    const cw = 480, ch = Math.round(cw * (v.videoHeight / v.videoWidth)) || 360;
    const cv = this._capCanvas; cv.width = cw; cv.height = ch;
    cv.getContext("2d").drawImage(v, 0, 0, cw, ch);
    const dataUrl = cv.toDataURL("image/jpeg", 0.6);
    rf.busy = true;
    const t0 = performance.now();
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), 4000);
    fetch("/api/predict_frame", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }), signal: ctrl.signal,
    })
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((d) => { rf.result = d; rf.lastAt = performance.now(); rf.latency = performance.now() - t0; })
      .catch(() => {})
      .finally(() => { clearTimeout(to); rf.busy = false; });
  },

  updateRealAccumulators(features) {
    const a = this.realAccum;
    const closed = features.eye_aspect_ratio < 0.20 || features.eye_closure_duration > 0.4;
    if (closed && !a.prevClosed) a.blinks++;
    a.prevClosed = closed;
    // A yawn is a wide-open mouth (MAR >= 0.55). Talking / smiling stays well
    // below that (~0.05-0.25). Hysteresis: it ends only once MAR < 0.40, so one
    // long yawn is counted once.
    if (!a.prevYawn && features.mouth_ratio >= YAWN_ON) { a.prevYawn = true; a.yawns++; }
    else if (a.prevYawn && features.mouth_ratio < YAWN_OFF) a.prevYawn = false;
  },

  maybeQueryBackend(f, now) {
    if (!this.backend.available || this.backend.busy || now - this.backend.lastAt < 600) return;
    this.backend.busy = true;
    const payload = {
      eye_aspect_ratio: f.eye_aspect_ratio, blink_rate: f.blink_rate,
      mouth_ratio: f.mouth_ratio, head_tilt: f.head_tilt,
      eye_closure_duration: f.eye_closure_duration, face_direction: f.face_direction,
    };
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), 1500);
    fetch("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload), signal: ctrl.signal,
    })
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((d) => {
        this.backend.lastState = d.status;
        this.backend.lastConf = d.confidence;
        this.backend.lastScore = d.fatigue_score;
        this.backend.lastAt = performance.now();
      })
      .catch(() => { this.backend.available && (this.backend.lastAt = performance.now()); })
      .finally(() => { clearTimeout(to); this.backend.busy = false; });
  },

  /* ---------------------------------------------------------- Rendering -- */
  render(f, score, state, risk, confidence, real) {
    // Gauge ring
    const off = this.gaugeCirc * (1 - score / 100);
    this.els.gaugeFill.style.strokeDashoffset = off.toFixed(1);
    this.els.gaugeFill.style.stroke = this.stateColor(state);
    this.els.gaugeValue.textContent = Math.round(score);

    // State chip
    this.els.stateChip.dataset.state = state;
    this.els.stateChipText.textContent = state;
    this.els.confValue.textContent = confidence ? `${Math.round(confidence * 100)}%` : "--%";

    // Risk
    this.els.riskValue.textContent = risk;
    this.els.riskValue.dataset.risk = risk;
    this.els.riskNeedle.style.left = `${clamp(score, 2, 98)}%`;

    // Metric bars — severity scale differs for real vs simulated features.
    const earSev = this.metricSeverity("eye_aspect_ratio", f.eye_aspect_ratio, real);
    this.setBar(this.els.earBar, this.els.earVal, f.eye_aspect_ratio.toFixed(2), (1 - earSev) * 100, earSev);
    const marSev = this.metricSeverity("mouth_ratio", f.mouth_ratio, real);
    this.setBar(this.els.marBar, this.els.marVal, f.mouth_ratio.toFixed(2), marSev * 100, marSev);
    const tiltSev = this.metricSeverity("head_tilt", f.head_tilt, real);
    this.setBar(this.els.tiltBar, this.els.tiltVal, `${f.head_tilt.toFixed(0)}°`, tiltSev * 100, tiltSev);
    const closSev = this.metricSeverity("eye_closure_duration", f.eye_closure_duration, real);
    this.setBar(this.els.closureBar, this.els.closureVal, `${f.eye_closure_duration.toFixed(1)} s`, closSev * 100, closSev);
    const gazeSev = this.metricSeverity("face_direction", f.face_direction, real);
    this.setBar(this.els.gazeBar, this.els.gazeVal, `${f.face_direction.toFixed(0)}°`, gazeSev * 100, gazeSev);

    // Blink panel
    this.els.blinkRate.textContent = Math.round(f.blink_rate);
    const closed = f._eyeClosed;
    this.els.eyeState.classList.toggle("closed", closed);
    this.els.eyeStateLabel.innerHTML = closed
      ? "Eyes Closed<small>Closure being timed</small>"
      : (f.blink_rate > 26 ? "Eyes Open<small>Elevated blink rate</small>"
                           : "Eyes Open<small>Normal blink cadence</small>");
  },

  metricSeverity(name, value, real) {
    // Returns 0..1 where higher = more fatigued (drives bar fill + colour).
    if (real) {
      const R = REAL_RANGES[name];
      if (name === "blink_rate") return clamp(Math.abs(value - 16) / 14, 0, 1);
      let s = (value - R[0]) / (R[1] - R[0]);
      if (name === "eye_aspect_ratio") s = 1 - s;   // lower EAR = more closed = worse
      return clamp(s, 0, 1);
    }
    return normalise(name, value);
  },

  setBar(bar, valEl, text, pct, sev) {
    valEl.textContent = text;
    bar.style.width = `${clamp(pct, 0, 100)}%`;
    bar.classList.toggle("warn", sev >= 0.45 && sev < 0.72);
    bar.classList.toggle("bad", sev >= 0.72);
  },

  updateStats(score, f) {
    this.peak = Math.max(this.peak, score);
    this.sumScore += score; this.nScore++;
    const secs = Math.floor((performance.now() - this.sessionStart) / 1000);
    const mm = String(Math.floor(secs / 60)).padStart(2, "0");
    const ss = String(secs % 60).padStart(2, "0");
    this.els.statDuration.textContent = `${mm}:${ss}`;
    this.els.statBlinks.textContent = f._totalBlinks;
    this.els.statYawns.textContent = f._totalYawns;
    this.els.statPeak.textContent = Math.round(this.peak);
    this.els.statAvg.textContent = Math.round(this.sumScore / this.nScore);
    this.els.statAlerts.textContent = this.alertsFired;
  },

  handleAlert(score, state, risk) {
    const danger = state === "DROWSY" || risk === "HIGH";
    const warning = !danger && (state === "TIRED" || risk === "MEDIUM");
    const box = this.els.alertBox;
    const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

    if (danger) {
      if (box.dataset.level !== "danger") this.alertsFired++;
      box.dataset.level = "danger";
      this.els.alertTitle.textContent = "DROWSINESS DETECTED";
      this.els.alertMsg.textContent = "Critical fatigue — pull over safely.";
      this.els.alertIcon.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12" y2="17"/></svg>';
      this.els.cameraWrap.classList.add("danger");
      this.els.alertClock.textContent = time;
      this.alarm.fire(true);
    } else if (warning) {
      box.dataset.level = "warning";
      this.els.alertTitle.textContent = "Early Fatigue Signs";
      this.els.alertMsg.textContent = "Reduced alertness — stay attentive.";
      this.els.alertIcon.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12" y2="16"/></svg>';
      this.els.cameraWrap.classList.remove("danger");
      this.els.alertClock.textContent = time;
      this.alarm.fire(false);
    } else {
      box.dataset.level = "none";
      this.els.alertTitle.textContent = "Driver Alert — Nominal";
      this.els.alertMsg.textContent = "All fatigue indicators within safe range.";
      this.els.alertIcon.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>';
      this.els.cameraWrap.classList.remove("danger");
    }
  },

  /* ---------------------------------------------------- History chart ---- */
  drawHistory() {
    const cv = this.els.historyChart;
    const ctx = cv.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth || 900, h = 140;
    cv.width = w * dpr; cv.height = h * dpr;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Gridlines
    ctx.strokeStyle = "rgba(42,50,66,0.55)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = (h / 4) * i + 0.5;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    // Drowsy threshold line (68%)
    const thrY = h - (SCORE_DROWSY / 100) * h;
    ctx.strokeStyle = "rgba(255,77,79,0.55)";
    ctx.setLineDash([5, 5]);
    ctx.beginPath(); ctx.moveTo(0, thrY); ctx.lineTo(w, thrY); ctx.stroke();
    ctx.setLineDash([]);

    if (this.history.length < 2) return;
    const n = this.history.length;
    const stepX = w / Math.max(n - 1, 1);

    // Area + line
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "rgba(79,140,255,0.35)");
    grad.addColorStop(1, "rgba(79,140,255,0.02)");
    ctx.beginPath();
    this.history.forEach((p, i) => {
      const x = i * stepX, y = h - (p.score / 100) * h;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.lineTo((n - 1) * stepX, h); ctx.lineTo(0, h); ctx.closePath();
    ctx.fillStyle = grad; ctx.fill();

    ctx.beginPath();
    this.history.forEach((p, i) => {
      const x = i * stepX, y = h - (p.score / 100) * h;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#4f8cff"; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();

    // Yawn markers
    ctx.fillStyle = "#ffb020";
    this.history.forEach((p, i) => {
      if (p.yawn) {
        const x = i * stepX, y = h - (p.score / 100) * h;
        ctx.beginPath(); ctx.arc(x, y, 2.5, 0, Math.PI * 2); ctx.fill();
      }
    });
  },

  /* ------------------------------------------------ Landmark overlay ----- */
  resizeOverlay() {
    const cv = this.els.overlay, wrap = this.els.cameraWrap;
    cv.width = wrap.clientWidth; cv.height = wrap.clientHeight;
  },
  clearOverlay() {
    const cv = this.els.overlay;
    cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
  },
  drawOverlay(f) {
    const cv = this.els.overlay;
    if (cv.width !== this.els.cameraWrap.clientWidth) this.resizeOverlay();
    const ctx = cv.getContext("2d");
    const w = cv.width, h = cv.height;
    ctx.clearRect(0, 0, w, h);
    const color = this.stateColor(this.els.stateChip.dataset.state);

    if (f._landmarks && f._landmarks.length > 300) {
      // Draw actual face mesh landmarks!
      let minX = 1, maxX = 0, minY = 1, maxY = 0;
      for (const pt of f._landmarks) {
         if (pt.x < minX) minX = pt.x;
         if (pt.x > maxX) maxX = pt.x;
         if (pt.y < minY) minY = pt.y;
         if (pt.y > maxY) maxY = pt.y;
      }
      const cx = ((minX + maxX) / 2) * w;
      const cy = ((minY + maxY) / 2) * h;
      const fw = ((maxX - minX) / 2) * w * 1.1;
      const fh = ((maxY - minY) / 2) * h * 1.1;

      ctx.strokeStyle = color + "66"; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.ellipse(cx, cy, fw, fh, 0, 0, Math.PI * 2); ctx.stroke();

      const drawEye = (x1, y1, x2, y2) => {
         const ex = ((x1 + x2) / 2) * w;
         const ey = ((y1 + y2) / 2) * h;
         const ew = Math.abs(x2 - x1) / 2 * w * 1.5;
         const openY = f._eyeClosed ? 1.5 : ew * 0.8;
         ctx.strokeStyle = f._eyeClosed ? "#ffb020cc" : color + "cc";
         ctx.beginPath(); ctx.ellipse(ex, ey, ew, openY, 0, 0, Math.PI * 2); ctx.stroke();
      };
      
      const le = f._landmarks[33], le_in = f._landmarks[133];
      const re = f._landmarks[263], re_in = f._landmarks[362];
      if (le && le_in) drawEye(le.x, le.y, le_in.x, le_in.y);
      if (re && re_in) drawEye(re_in.x, re_in.y, re.x, re.y);

      const ml = f._landmarks[61], mr = f._landmarks[291];
      if (ml && mr) {
         const mx = ((ml.x + mr.x) / 2) * w;
         const my = ((ml.y + mr.y) / 2) * h;
         const mw = Math.abs(mr.x - ml.x) / 2 * w;
         const mh = 3 + normalise("mouth_ratio", f.mouth_ratio) * 18;
         ctx.strokeStyle = f._yawning ? "#ff4d4fcc" : color + "aa";
         ctx.beginPath(); ctx.ellipse(mx, my, mw, mh, 0, 0, Math.PI * 2); ctx.stroke();
      }
    } else {
      // Fallback synthetic mesh
      const cx = w * 0.5, cy = h * 0.52;
      const fw = Math.min(w, h) * 0.30, fh = fw * 1.28;
      const jitter = () => (Math.random() - 0.5) * 1.4;

      ctx.strokeStyle = color + "66"; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.ellipse(cx, cy, fw, fh, 0, 0, Math.PI * 2); ctx.stroke();

      const openY = f._eyeClosed ? 1.5 : 6;
      const drawEye = (ex) => {
        ctx.strokeStyle = f._eyeClosed ? "#ffb020cc" : color + "cc";
        ctx.beginPath();
        ctx.ellipse(ex, cy - fh * 0.18, fw * 0.34, openY, 0, 0, Math.PI * 2);
        ctx.stroke();
      };
      drawEye(cx - fw * 0.42); drawEye(cx + fw * 0.42);

      const mh = 3 + normalise("mouth_ratio", f.mouth_ratio) * 18;
      ctx.strokeStyle = f._yawning ? "#ff4d4fcc" : color + "aa";
      ctx.beginPath();
      ctx.ellipse(cx, cy + fh * 0.45, fw * 0.36, mh, 0, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = color + "aa";
      for (let i = 0; i < 34; i++) {
        const a = (i / 34) * Math.PI * 2;
        const x = cx + Math.cos(a) * fw + jitter();
        const y = cy + Math.sin(a) * fh + jitter();
        ctx.beginPath(); ctx.arc(x, y, 1.1, 0, Math.PI * 2); ctx.fill();
      }
    }
  },

  /* ----------------------------------------------------------- Helpers --- */
  stateColor(state) {
    return state === "DROWSY" ? "#ff4d4f" : state === "TIRED" ? "#ffb020" : "#22c55e";
  },
  setHealth(el, ok, text) {
    el.classList.toggle("muted", !ok);
    el.querySelector("span:last-child").textContent = text;
    el.querySelector(".dot").style.background = ok ? "var(--success)" : "var(--muted)";
  },
  startClock() {
    const tick = () => {
      this.els.clock.textContent = new Date().toLocaleTimeString([], { hour12: false });
    };
    tick(); setInterval(tick, 1000);
  },
};

document.addEventListener("DOMContentLoaded", () => App.init());
