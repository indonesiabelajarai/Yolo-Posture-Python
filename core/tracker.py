"""
core/tracker.py
---------------
Session-level statistics tracker with JSON session logging.

Accumulates per-frame posture data across an entire session and can write
a structured JSON report to data/session_logs/ on exit.

JSON report fields
------------------
  model_used              — model name string
  session_start           — ISO-8601 timestamp
  session_end             — ISO-8601 timestamp
  duration_seconds        — total session length
  frames_analyzed         — total frames where a person was detected
  good_posture_frames     — frames classified GOOD
  bad_posture_frames      — frames classified BAD
  good_posture_percentage — good / (good + bad) × 100
  avg_neck_angle          — mean neck angle over all analyzed frames
  avg_shoulder_angle      — mean shoulder angle
  avg_back_angle          — mean back angle
  alert_count             — how many distinct posture alerts fired
  posture_timeline        — list of snapshots taken every 5 seconds:
                            [{timestamp, status, neck, shoulder, back}, ...]
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path


# Path resolution: tracker.py is in core/, so parent.parent = project root
_PROJECT_ROOT     = Path(__file__).resolve().parent.parent
_SESSION_LOGS_DIR = _PROJECT_ROOT / "data" / "session_logs"

# How often to add a snapshot to the posture timeline (seconds)
_TIMELINE_INTERVAL = 5.0


class SessionTracker:
    """
    Accumulates posture and angle data across the monitoring session.

    Call update() once per analyzed frame.
    Call finalize_and_save() when the session ends.
    """

    def __init__(self, model_name: str = "Unknown"):
        """
        Parameters
        ----------
        model_name : str
            Human-readable model name stored in the JSON log.
        """
        self.model_name      = model_name
        self._session_start  = time.monotonic()
        self._start_dt       = datetime.now()
        self._last_tick      = time.monotonic()

        # ── Wall-clock time buckets (seconds) ────────────────────────────
        self.time_sitting     = 0.0
        self.time_standing    = 0.0
        self.time_unknown_pos = 0.0
        self.time_good        = 0.0
        self.time_bad         = 0.0
        self.time_unknown_posture = 0.0

        # ── Continuous bad-posture streak ────────────────────────────────
        # Set to the monotonic time when bad posture first started; reset to
        # None when posture returns to GOOD.  UNKNOWN frames freeze the streak
        # (brief detection gaps should not dismiss an active warning).
        self._bad_streak_start: float | None = None
        self.continuous_bad_duration: float  = 0.0

        # ── Frame counters ────────────────────────────────────────────────
        self.frames_analyzed     = 0   # frames where a person was detected
        self.good_posture_frames = 0
        self.bad_posture_frames  = 0

        # ── Running angle sums for per-session averages ───────────────────
        self._neck_sum     = 0.0;  self._neck_n     = 0
        self._shoulder_sum = 0.0;  self._shoulder_n = 0
        self._back_sum     = 0.0;  self._back_n     = 0

        # ── Posture timeline (snapshot every _TIMELINE_INTERVAL seconds) ─
        self._last_snapshot_time = self._session_start
        self.posture_timeline: list[dict] = []

        # ── Current state cache ───────────────────────────────────────────
        self.current_posture  = "UNKNOWN"
        self.current_position = "unknown"

    # ── Per-frame update ──────────────────────────────────────────────────────

    def update(self,
               posture_status: str,
               position_status: str,
               neck_angle:     float | None = None,
               shoulder_angle: float | None = None,
               back_angle:     float | None = None) -> None:
        """
        Advance all counters by the elapsed time since the last call.

        Parameters
        ----------
        posture_status  : 'GOOD' | 'BAD' | 'UNKNOWN'
        position_status : 'sitting' | 'standing' | 'unknown'
        neck_angle      : neck inclination in degrees (or None)
        shoulder_angle  : shoulder tilt in degrees (or None)
        back_angle      : back lean in degrees (or None)
        """
        now = time.monotonic()
        dt  = now - self._last_tick
        self._last_tick = now

        self.current_posture  = posture_status
        self.current_position = position_status

        # ── Time-based position buckets ───────────────────────────────────
        if position_status == "sitting":
            self.time_sitting  += dt
        elif position_status == "standing":
            self.time_standing += dt
        else:
            self.time_unknown_pos += dt

        # ── Time-based posture buckets + streak management ────────────────
        if posture_status == "GOOD":
            self.time_good += dt
            self._bad_streak_start       = None
            self.continuous_bad_duration = 0.0

        elif posture_status == "BAD":
            self.time_bad += dt
            if self._bad_streak_start is None:
                self._bad_streak_start = now
            self.continuous_bad_duration = now - self._bad_streak_start

        else:  # UNKNOWN — do not reset the streak but don't grow bad timer
            self.time_unknown_posture += dt

        # ── Frame-count tracking (only when posture is classified) ────────
        if posture_status in ("GOOD", "BAD"):
            self.frames_analyzed += 1
            if posture_status == "GOOD":
                self.good_posture_frames += 1
            else:
                self.bad_posture_frames += 1

        # ── Accumulate angles for session averages ────────────────────────
        if neck_angle is not None:
            self._neck_sum     += neck_angle;     self._neck_n     += 1
        if shoulder_angle is not None:
            self._shoulder_sum += shoulder_angle; self._shoulder_n += 1
        if back_angle is not None:
            self._back_sum     += back_angle;     self._back_n     += 1

        # ── Posture timeline snapshot (every _TIMELINE_INTERVAL seconds) ─
        if now - self._last_snapshot_time >= _TIMELINE_INTERVAL:
            self._last_snapshot_time = now
            self.posture_timeline.append({
                "timestamp": round(now - self._session_start, 1),
                "status":    posture_status,
                "neck":      round(neck_angle,     2) if neck_angle     is not None else None,
                "shoulder":  round(shoulder_angle, 2) if shoulder_angle is not None else None,
                "back":      round(back_angle,     2) if back_angle     is not None else None,
            })

    # ── Session-level queries ─────────────────────────────────────────────────

    def get_session_duration(self) -> float:
        """Total elapsed seconds since the session started."""
        return time.monotonic() - self._session_start

    def get_posture_score(self) -> float | None:
        """
        Good-posture percentage over all classified (good + bad) time.
        Returns None if fewer than 2 seconds of classified data exist.
        """
        classified = self.time_good + self.time_bad
        if classified < 2.0:
            return None
        return (self.time_good / classified) * 100.0

    # ── Session log ───────────────────────────────────────────────────────────

    def finalize_and_save(self, alert_count: int = 0) -> Path | None:
        """
        Compute final statistics and write a JSON session log.

        Parameters
        ----------
        alert_count : int
            Number of posture alerts that fired during the session
            (provided by the AlertSystem).

        Returns
        -------
        Path to the saved file, or None if saving failed.
        """
        end_dt    = datetime.now()
        duration  = self.get_session_duration()
        classified = self.good_posture_frames + self.bad_posture_frames

        # Compute per-session angle averages
        avg_neck     = (self._neck_sum     / self._neck_n    ) if self._neck_n     else None
        avg_shoulder = (self._shoulder_sum / self._shoulder_n) if self._shoulder_n else None
        avg_back     = (self._back_sum     / self._back_n    ) if self._back_n     else None

        log = {
            "model_used":              self.model_name,
            "session_start":           self._start_dt.isoformat(timespec="seconds"),
            "session_end":             end_dt.isoformat(timespec="seconds"),
            "duration_seconds":        round(duration, 1),
            "frames_analyzed":         self.frames_analyzed,
            "good_posture_frames":     self.good_posture_frames,
            "bad_posture_frames":      self.bad_posture_frames,
            "good_posture_percentage": round((self.good_posture_frames / classified * 100)
                                              if classified else 0.0, 2),
            "avg_neck_angle":      round(avg_neck,     2) if avg_neck     is not None else None,
            "avg_shoulder_angle":  round(avg_shoulder, 2) if avg_shoulder is not None else None,
            "avg_back_angle":      round(avg_back,     2) if avg_back     is not None else None,
            "alert_count":         alert_count,
            "posture_timeline":    self.posture_timeline,
        }

        # Create output directory if it doesn't exist yet
        _SESSION_LOGS_DIR.mkdir(parents=True, exist_ok=True)

        # Filename: session_<ModelName>_<YYYY-MM-DD_HH-MM-SS>.json
        safe_name = self.model_name.replace(" ", "_").replace("/", "-")
        filename  = f"session_{safe_name}_{self._start_dt.strftime('%Y-%m-%d_%H-%M-%S')}.json"
        log_path  = _SESSION_LOGS_DIR / filename

        try:
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(log, f, indent=2)
            print(f"[Tracker] Session log saved → {log_path}")
            return log_path
        except OSError as exc:
            print(f"[Tracker] Warning: could not save session log: {exc}")
            return None

    # ── Terminal summary ──────────────────────────────────────────────────────

    @staticmethod
    def _fmt(seconds: float) -> str:
        """Format a duration as MM:SS."""
        total = max(0, int(seconds))
        return f"{total // 60:02d}:{total % 60:02d}"

    def print_summary(self) -> None:
        """Print a formatted session summary to stdout on exit."""
        score = self.get_posture_score()
        dur   = self.get_session_duration()
        ft    = self._fmt

        print()
        print("╔══════════════════════════════════════════════╗")
        print("║              SESSION SUMMARY                 ║")
        print("╠══════════════════════════════════════════════╣")
        print(f"║  Model               :  {self.model_name:<20}║")
        print(f"║  Total duration      :  {ft(dur):<20}║")
        print(f"║  Time sitting        :  {ft(self.time_sitting):<20}║")
        print(f"║  Time standing       :  {ft(self.time_standing):<20}║")
        print("║──────────────────────────────────────────────║")
        print(f"║  Good posture time   :  {ft(self.time_good):<20}║")
        print(f"║  Bad posture time    :  {ft(self.time_bad):<20}║")
        print(f"║  Frames analyzed     :  {self.frames_analyzed:<20}║")

        if score is not None:
            grade = ("Excellent" if score >= 85 else
                     "Good"      if score >= 70 else
                     "Fair"      if score >= 50 else "Needs work")
            print(f"║  Posture score       :  {score:5.1f}%  ({grade}){' ' * (11 - len(grade))}║")
        else:
            print("║  Posture score       :  N/A (insufficient data)   ║")

        print("╚══════════════════════════════════════════════╝")
        print()
