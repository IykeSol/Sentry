"""
alert_system.py
===============
Driver-alerting subsystem.

Generates escalating warnings when sustained fatigue is detected:

* audible alarm (cross-platform best effort)
* visual warning overlay flags (consumed by the live OpenCV view / frontend)
* flashing alert state
* danger notification payload

The alarm respects a cooldown so the driver is not bombarded, and escalates
from a single chirp (TIRED) to a continuous tone (DROWSY / HIGH risk).
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

from utils import ALERT_COOLDOWN_SECONDS, ALERT_SCORE_THRESHOLD, get_logger

logger = get_logger("alert_system")


@dataclass
class AlertState:
    """Snapshot of the current alert condition for UI consumption."""

    active: bool
    level: str            # "none" | "warning" | "danger"
    flashing: bool
    message: str
    score: float
    risk: str


def _beep(frequency: int = 880, duration_ms: int = 400) -> None:
    """Best-effort cross-platform audible beep (non-fatal if unavailable)."""
    try:
        if sys.platform.startswith("win"):
            import winsound

            winsound.Beep(frequency, duration_ms)
            return
    except Exception:  # pragma: no cover - platform dependent
        pass
    # POSIX / fallback: terminal bell.
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except Exception:  # pragma: no cover
        pass


class AlertSystem:
    """Stateful alert manager with cooldown and escalation."""

    def __init__(
        self,
        score_threshold: float = ALERT_SCORE_THRESHOLD,
        cooldown: float = ALERT_COOLDOWN_SECONDS,
        enable_sound: bool = True,
    ) -> None:
        self.score_threshold = score_threshold
        self.cooldown = cooldown
        self.enable_sound = enable_sound
        self._last_alarm_at = 0.0
        self._flash = False

    def evaluate(self, fatigue_score: float, state: str, risk: str) -> AlertState:
        """Assess the current reading and (optionally) fire an alarm."""
        now = time.time()
        danger = state == "DROWSY" or risk == "HIGH" or fatigue_score >= self.score_threshold
        warning = (not danger) and (state == "TIRED" or risk == "MEDIUM")

        if danger:
            level, message = "danger", "DROWSINESS DETECTED — PULL OVER SAFELY"
            self._flash = not self._flash
            if self.enable_sound and (now - self._last_alarm_at) >= self.cooldown:
                self._last_alarm_at = now
                self._fire_alarm(continuous=True)
        elif warning:
            level, message = "warning", "Early fatigue signs — stay attentive"
            self._flash = False
            if self.enable_sound and (now - self._last_alarm_at) >= self.cooldown * 2:
                self._last_alarm_at = now
                self._fire_alarm(continuous=False)
        else:
            level, message = "none", "Driver alert — nominal"
            self._flash = False

        return AlertState(
            active=danger or warning,
            level=level,
            flashing=self._flash and danger,
            message=message,
            score=round(fatigue_score, 1),
            risk=risk,
        )

    def _fire_alarm(self, continuous: bool) -> None:
        """Play the alarm in a background thread so it never blocks the loop."""

        def _run() -> None:
            if continuous:
                for _ in range(3):
                    _beep(frequency=1040, duration_ms=300)
                    time.sleep(0.05)
            else:
                _beep(frequency=720, duration_ms=200)

        threading.Thread(target=_run, daemon=True).start()
        logger.debug("Alarm fired (continuous=%s).", continuous)


__all__ = ["AlertSystem", "AlertState"]
