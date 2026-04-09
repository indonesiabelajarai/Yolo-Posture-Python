"""
alerts.py
---------
Posture alert system — sound + visual.

Triggers when bad posture has been held continuously for longer than
BAD_POSTURE_THRESHOLD seconds (default 5 s).

Sound  : winsound.Beep() — built into Python on Windows, no extra install.
         A cooldown prevents the beep from firing on every frame.
Visual : a red border drawn around the frame plus a centred warning banner.
"""

import time
import numpy as np
import cv2


# ── Configuration ─────────────────────────────────────────────────────────────
BAD_POSTURE_THRESHOLD = 5.0    # seconds of continuous bad posture → alert
BEEP_COOLDOWN         = 10.0   # minimum seconds between consecutive beeps
BEEP_FREQUENCY        = 880    # Hz  (A5 — clearly audible but not harsh)
BEEP_DURATION_MS      = 350    # milliseconds


class AlertSystem:
    """
    Manages posture alerts.

    Usage
    -----
    1. Instantiate once at startup.
    2. Call `update(continuous_bad_duration)` every frame.
    3. Call `draw_alert(frame)` to overlay the visual warning.
    4. Call `cleanup()` on exit.
    """

    def __init__(self):
        self.alert_active     = False
        self._last_beep_time  = 0.0
        self._sound_available = False
        self._init_sound()

    # ── Initialisation ─────────────────────────────────────────────────────────

    def _init_sound(self):
        """
        Verify that winsound (Windows built-in) is available.
        Degrades gracefully to visual-only on non-Windows platforms.
        """
        try:
            import winsound as _ws
            self._winsound        = _ws
            self._sound_available = True
            print("[AlertSystem] Sound initialised (winsound)  ✓")
        except ImportError:
            print("[AlertSystem] winsound unavailable — visual alerts only.")

    def _make_beep(self):
        """Placeholder — kept for API symmetry; winsound needs no pre-generation."""
        pass

    # ── Per-frame update ───────────────────────────────────────────────────────

    def update(self, continuous_bad_duration: float):
        """
        Decide whether the alert is active and fire a beep if warranted.

        Parameters
        ----------
        continuous_bad_duration : seconds the user has been in bad posture
                                  without interruption (from SessionTracker)
        """
        if continuous_bad_duration >= BAD_POSTURE_THRESHOLD:
            self.alert_active = True
            self._maybe_beep()
        else:
            self.alert_active = False

    def _maybe_beep(self):
        """Play the beep sound unless it was played recently (cooldown)."""
        if not self._sound_available:
            return
        now = time.monotonic()
        if now - self._last_beep_time >= BEEP_COOLDOWN:
            try:
                # winsound.Beep blocks the calling thread for BEEP_DURATION_MS,
                # so run it in a daemon thread to avoid dropping frames.
                import threading
                threading.Thread(
                    target=self._winsound.Beep,
                    args=(BEEP_FREQUENCY, BEEP_DURATION_MS),
                    daemon=True,
                ).start()
                self._last_beep_time = now
            except Exception as exc:
                print(f"[AlertSystem] Beep playback failed: {exc}")

    # ── Visual overlay ─────────────────────────────────────────────────────────

    def draw_alert(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw a red warning overlay on *frame* when the alert is active.

        Overlay consists of:
          - A semi-transparent red border around the entire frame
          - A filled red banner at the top with white warning text

        Returns the modified frame (in-place modification + returned).
        """
        if not self.alert_active:
            return frame

        h, w = frame.shape[:2]

        # ── Red border ────────────────────────────────────────────────────────
        border_overlay = frame.copy()
        cv2.rectangle(border_overlay, (0, 0), (w - 1, h - 1), (0, 0, 230), 28)
        cv2.addWeighted(border_overlay, 0.55, frame, 0.45, 0, frame)

        # ── Warning banner ────────────────────────────────────────────────────
        banner_h  = 52
        banner_w  = 460
        bx        = (w - banner_w) // 2
        by        = 14

        # Filled background
        cv2.rectangle(frame, (bx, by), (bx + banner_w, by + banner_h),
                      (0, 0, 180), cv2.FILLED)
        # Border
        cv2.rectangle(frame, (bx, by), (bx + banner_w, by + banner_h),
                      (20, 20, 255), 2)

        # Warning text — centred inside banner
        msg       = "!  POSTURE ALERT — SIT UP STRAIGHT  !"
        font      = cv2.FONT_HERSHEY_SIMPLEX
        scale     = 0.62
        thickness = 2
        (tw, th), _ = cv2.getTextSize(msg, font, scale, thickness)
        tx = bx + (banner_w - tw) // 2
        ty = by + (banner_h + th) // 2 - 2
        cv2.putText(frame, msg, (tx, ty), font, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

        return frame

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def cleanup(self):
        """No resources to release for winsound. Kept for API symmetry."""
        pass
