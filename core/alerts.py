"""
core/alerts.py
--------------
Posture alert system — sound + visual overlay.

Triggers when continuous bad posture exceeds BAD_POSTURE_THRESHOLD (5 s).

Sound
-----
  Uses winsound.Beep() (Windows built-in, no install required).
  Falls back to visual-only on non-Windows platforms.
  A cooldown (BEEP_COOLDOWN) prevents the beep from firing every frame.

Visual
------
  A red border drawn around the entire frame plus a centred warning banner.
  The tkinter camera border flashes red (handled in the dashboard).

Alert count
-----------
  self.alert_count tracks how many new alert episodes occurred
  (transitions from inactive → active), which is saved in the session log.
"""

from __future__ import annotations
import time
import threading

import cv2
import numpy as np


# ── Configuration ─────────────────────────────────────────────────────────────
BAD_POSTURE_THRESHOLD = 5.0    # seconds of continuous bad posture → alert
BEEP_COOLDOWN         = 10.0   # minimum seconds between consecutive beeps
BEEP_FREQUENCY        = 880    # Hz  (A5 — clearly audible, not harsh)
BEEP_DURATION_MS      = 350    # milliseconds


class AlertSystem:
    """
    Manages posture alerts (sound + visual).

    Usage
    -----
    1. Instantiate once at startup.
    2. Call update(continuous_bad_duration) every frame.
    3. Call draw_alert(frame) to overlay the visual warning on the camera feed.
    4. Read alert_count at session end for the JSON log.
    5. Call cleanup() on exit (no-op currently, kept for API symmetry).
    """

    def __init__(self):
        self.alert_active    = False    # True when posture has been bad long enough
        self.alert_count     = 0       # number of distinct alert episodes this session
        self._last_beep_time = 0.0
        self._sound_available = False
        self._init_sound()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_sound(self) -> None:
        """
        Try to import winsound (Windows only).
        If unavailable, alerts degrade to visual-only.
        """
        try:
            import winsound as _ws
            self._winsound        = _ws
            self._sound_available = True
            print("[AlertSystem] Sound initialised (winsound) OK")
        except ImportError:
            print("[AlertSystem] winsound unavailable — visual alerts only.")

    # ── Per-frame update ──────────────────────────────────────────────────────

    def update(self, continuous_bad_duration: float) -> None:
        """
        Decide whether the alert should be active and fire a beep if warranted.

        Parameters
        ----------
        continuous_bad_duration : seconds the user has been in bad posture
                                  without a GOOD interruption (from SessionTracker)
        """
        was_active = self.alert_active

        if continuous_bad_duration >= BAD_POSTURE_THRESHOLD:
            self.alert_active = True
            # Count each new episode (transition from inactive → active)
            if not was_active:
                self.alert_count += 1
            self._maybe_beep()
        else:
            self.alert_active = False

    def _maybe_beep(self) -> None:
        """
        Play the beep sound unless the cooldown period has not elapsed yet.
        Runs the blocking winsound.Beep call in a daemon thread so it does
        not drop frames in the main loop.
        """
        if not self._sound_available:
            return
        now = time.monotonic()
        if now - self._last_beep_time >= BEEP_COOLDOWN:
            try:
                threading.Thread(
                    target=self._winsound.Beep,
                    args=(BEEP_FREQUENCY, BEEP_DURATION_MS),
                    daemon=True,
                ).start()
                self._last_beep_time = now
            except Exception as exc:
                print(f"[AlertSystem] Beep failed: {exc}")

    # ── Visual overlay ────────────────────────────────────────────────────────

    def draw_alert(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw a red warning overlay on *frame* when the alert is active.

        Overlay consists of:
          • A semi-transparent red border around the entire frame
          • A filled red banner at the top-centre with warning text

        Modifies *frame* in-place AND returns it.
        """
        if not self.alert_active:
            return frame

        h, w = frame.shape[:2]

        # ── Red border ────────────────────────────────────────────────────
        border = frame.copy()
        cv2.rectangle(border, (0, 0), (w - 1, h - 1), (0, 0, 220), 28)
        cv2.addWeighted(border, 0.55, frame, 0.45, 0, frame)

        # ── Warning banner ────────────────────────────────────────────────
        msg       = "!  POSTURE ALERT — SIT UP STRAIGHT  !"
        font      = cv2.FONT_HERSHEY_SIMPLEX
        scale     = 0.62
        thick     = 2
        banner_w  = 460
        banner_h  = 52
        bx        = (w - banner_w) // 2
        by        = 14

        cv2.rectangle(frame, (bx, by), (bx + banner_w, by + banner_h),
                      (0, 0, 175), cv2.FILLED)
        cv2.rectangle(frame, (bx, by), (bx + banner_w, by + banner_h),
                      (20, 20, 255), 2)

        (tw, th), _ = cv2.getTextSize(msg, font, scale, thick)
        tx = bx + (banner_w - tw) // 2
        ty = by + (banner_h + th) // 2 - 2
        cv2.putText(frame, msg, (tx, ty), font, scale,
                    (255, 255, 255), thick, cv2.LINE_AA)

        return frame

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def cleanup(self) -> None:
        """No resources to release.  Kept for API symmetry."""
        pass
