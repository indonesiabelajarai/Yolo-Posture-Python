"""
tracker.py
----------
Session-level statistics tracker.

Tracks across the entire session:
  - Time spent sitting vs standing
  - Time spent in good vs bad posture
  - Continuous bad-posture streak duration (used to trigger alerts)
  - Overall posture score (% of monitored time in good posture)
  - A formatted summary for terminal output on exit
"""

import time


class SessionTracker:
    """
    Accumulates per-frame posture and position states into session statistics.

    Call `update(posture_status, position_status)` once per analysed frame.
    The tracker measures real wall-clock time between calls, so irregular
    frame rates are handled correctly.
    """

    def __init__(self):
        self._session_start  = time.monotonic()
        self._last_tick      = time.monotonic()

        # ── Cumulative time buckets (seconds) ────────────────────────────────
        self.time_sitting    = 0.0
        self.time_standing   = 0.0
        self.time_unknown_pos = 0.0

        self.time_good       = 0.0
        self.time_bad        = 0.0
        self.time_unknown_posture = 0.0

        # ── Continuous bad-posture streak ────────────────────────────────────
        # Reset to None when posture becomes GOOD; set to current time when
        # it first turns BAD.  UNKNOWN frames do not reset the streak — brief
        # detection losses should not dismiss an active bad-posture warning.
        self._bad_streak_start: float | None = None
        self.continuous_bad_duration: float  = 0.0

        # ── Last known states ────────────────────────────────────────────────
        self.current_posture  = 'UNKNOWN'
        self.current_position = 'unknown'

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, posture_status: str, position_status: str):
        """
        Advance all counters by the time elapsed since the last call.

        Parameters
        ----------
        posture_status  : 'GOOD' | 'BAD' | 'UNKNOWN'
        position_status : 'sitting' | 'standing' | 'unknown'
        """
        now = time.monotonic()
        dt  = now - self._last_tick
        self._last_tick = now

        self.current_posture  = posture_status
        self.current_position = position_status

        # ── Position buckets ─────────────────────────────────────────────────
        if position_status == 'sitting':
            self.time_sitting  += dt
        elif position_status == 'standing':
            self.time_standing += dt
        else:
            self.time_unknown_pos += dt

        # ── Posture buckets ──────────────────────────────────────────────────
        if posture_status == 'GOOD':
            self.time_good += dt
            # Clear bad streak
            self._bad_streak_start       = None
            self.continuous_bad_duration = 0.0

        elif posture_status == 'BAD':
            self.time_bad += dt
            # Start or extend bad streak
            if self._bad_streak_start is None:
                self._bad_streak_start = now
            self.continuous_bad_duration = now - self._bad_streak_start

        else:  # UNKNOWN — do not reset streak, but do not grow bad timer either
            self.time_unknown_posture += dt
            if self._bad_streak_start is not None:
                # Freeze the duration rather than incrementing it
                pass

    def get_session_duration(self) -> float:
        """Total elapsed time since the session started (seconds)."""
        return time.monotonic() - self._session_start

    def get_posture_score(self) -> float | None:
        """
        Good-posture percentage over all *classified* (good + bad) time.

        Returns None if fewer than 2 seconds of classified data exist
        (not enough to be meaningful).
        """
        classified = self.time_good + self.time_bad
        if classified < 2.0:
            return None
        return (self.time_good / classified) * 100.0

    # ── Terminal summary ──────────────────────────────────────────────────────

    @staticmethod
    def _fmt(seconds: float) -> str:
        """Format a duration in seconds as MM:SS."""
        total = max(0, int(seconds))
        return f"{total // 60:02d}:{total % 60:02d}"

    def print_summary(self):
        """
        Print a formatted session summary to stdout.
        Called when the user presses Q to quit.
        """
        score = self.get_posture_score()
        dur   = self.get_session_duration()
        ft    = self._fmt

        print()
        print("╔══════════════════════════════════════════════╗")
        print("║              SESSION SUMMARY                 ║")
        print("╠══════════════════════════════════════════════╣")
        print(f"║  Total duration      :  {ft(dur):<20}║")
        print(f"║  Time sitting        :  {ft(self.time_sitting):<20}║")
        print(f"║  Time standing       :  {ft(self.time_standing):<20}║")
        print("║──────────────────────────────────────────────║")
        print(f"║  Good posture time   :  {ft(self.time_good):<20}║")
        print(f"║  Bad posture time    :  {ft(self.time_bad):<20}║")

        if score is not None:
            grade = "Excellent" if score >= 85 else \
                    "Good"      if score >= 70 else \
                    "Fair"      if score >= 50 else "Needs work"
            print(f"║  Posture score       :  {score:5.1f}%  ({grade}){' ' * (11 - len(grade))}║")
        else:
            print(f"║  Posture score       :  N/A (insufficient data)   ║")

        print("╚══════════════════════════════════════════════╝")
        print()
