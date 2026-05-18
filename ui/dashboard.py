"""
ui/dashboard.py
---------------
Tkinter dashboard for the posture analyzer — model-agnostic.

Layout
------
  ┌────────────────────────────────────────┬─────────────────────┐
  │  Live webcam feed                      │  MODEL NAME         │
  │  • skeleton overlay (model-rendered)   │  ─────────────────  │
  │  • GOOD / BAD badge (top-right)        │  ① Neck             │
  │  • Sitting / Standing label            │  ② Shoulder         │
  │  • FPS counter (top-left)              │  ③ Back             │
  │  • Red alert border when alerting      │  ─────────────────  │
  │                                        │  Overall STATUS     │
  │                                        │  Position           │
  │                                        │  ─────────────────  │
  │                                        │  Score / Timer      │
  │                                        │  FPS               │
  ├────────────────────────────────────────┴─────────────────────┤
  │  [Sit in best posture → CALIBRATE]               [✕ Quit]   │
  └──────────────────────────────────────────────────────────────┘

State machine
-------------
  S_IDLE  → user sees webcam feed; calibration not started
  S_CAL   → 3-second sample-collection window (countdown shown on feed)
  S_MON   → live monitoring; tracker / alerts are active

All three pose models produce identical dashboard output for fair comparison.
FPS is measured and displayed to allow direct model-speed comparison.
"""

from __future__ import annotations

import collections
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk

from core.posture_analyzer import PostureAnalyzer
from core.tracker import SessionTracker
from core.alerts import AlertSystem


# ── Display configuration ─────────────────────────────────────────────────────
CAMERA_INDEX     = 0
DISPLAY_W        = 900    # pixel width of the camera canvas
DISPLAY_H        = 506    # pixel height (maintains 16:9 from 1280×720 capture)
CAPTURE_WIDTH    = 1280
CAPTURE_HEIGHT   = 720
DETECTION_CONF   = 0.50   # person-detection confidence (used by YOLOv8)
CALIBRATION_SECS = 3      # seconds to hold good posture during calibration
REFRESH_MS       = 30     # tkinter after() interval (~33 fps ceiling)

# ── Dark GitHub-style colour palette ─────────────────────────────────────────
C_BG      = "#0d1117"
C_PANEL   = "#161b22"
C_BORDER  = "#30363d"
C_TEXT    = "#e6edf3"
C_DIM     = "#8b949e"
C_GOOD    = "#3fb950"
C_BAD     = "#f85149"
C_WARN    = "#d29922"
C_ACCENT  = "#1f6feb"
C_BTN_CAL = "#1f6feb"
C_BTN_Q   = "#21262d"


# ── Shadow text helper (readable on any background) ───────────────────────────
def _shadow_text(frame: np.ndarray, text: str, pos: tuple,
                 font, scale: float, color: tuple, thick: int,
                 center: bool = False) -> None:
    """Draw text with a 1-px dark shadow for readability on busy backgrounds."""
    (tw, _), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = pos
    if center:
        x -= tw // 2
    cv2.putText(frame, text, (x + 1, y + 1), font, scale,
                (10, 10, 10), thick + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


# ── Main application ──────────────────────────────────────────────────────────

class PostureApp:
    """
    Main tkinter posture monitoring application.

    Parameters
    ----------
    root  : tk.Tk root window
    model : any BaseModel subclass (already loaded)
    """

    S_IDLE = "idle"
    S_CAL  = "calibrating"
    S_MON  = "monitoring"

    def __init__(self, root: tk.Tk, model):
        self.root  = root
        self.model = model

        root.title(f"Posture Analyzer — {model.get_model_name()}")
        root.configure(bg=C_BG)
        root.resizable(False, False)

        # ── State machine ────────────────────────────────────────────────
        self._state       = self.S_IDLE
        self._cal_samples = []
        self._cal_start   = 0.0

        # ── Analysis result (reset each frame in S_MON) ──────────────────
        self._analysis = _empty_analysis()

        # ── Core modules ─────────────────────────────────────────────────
        self._analyzer = PostureAnalyzer()
        self._tracker  = SessionTracker(model_name=model.get_model_name())
        self._alerts   = AlertSystem()

        # ── FPS tracking (rolling window of 60 frame timestamps) ─────────
        self._frame_times: collections.deque[float] = collections.deque(maxlen=60)
        self._fps = 0.0

        # ── Open webcam ──────────────────────────────────────────────────
        self._cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self._cap.isOpened():
            print(f"[Dashboard] Cannot open camera {CAMERA_INDEX}.")
            sys.exit(1)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print("[Dashboard] Camera ready.")

        # ── Build UI ─────────────────────────────────────────────────────
        self._build_ui()

        # ── Key bindings / close protocol ────────────────────────────────
        root.bind("<q>", lambda _: self._quit())
        root.bind("<Q>", lambda _: self._quit())
        root.protocol("WM_DELETE_WINDOW", self._quit)

        # ── Start main loop ───────────────────────────────────────────────
        root.after(200, self._loop)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        """Create all tkinter widgets."""

        # Row 1: camera canvas + stats panel
        row1 = tk.Frame(self.root, bg=C_BG)
        row1.pack(fill="both", expand=True, padx=12, pady=(12, 6))

        # Camera canvas wrapped in a coloured border frame
        self._cam_border = tk.Frame(row1, bg=C_BORDER, bd=0)
        self._cam_border.pack(side="left", padx=(0, 10))
        self._canvas = tk.Canvas(
            self._cam_border,
            width=DISPLAY_W, height=DISPLAY_H,
            bg="#000000", highlightthickness=0,
        )
        self._canvas.pack(padx=2, pady=2)

        # Stats panel (right side)
        panel = tk.Frame(row1, bg=C_PANEL, width=280)
        panel.pack(side="left", fill="y")
        panel.pack_propagate(False)
        self._build_stats_panel(panel)

        # Row 2: buttons
        row2 = tk.Frame(self.root, bg=C_BG)
        row2.pack(fill="x", padx=12, pady=(0, 12))

        self._cal_btn = tk.Button(
            row2,
            text="▶   Sit straight in best posture, then click to CALIBRATE",
            bg=C_BTN_CAL, fg=C_TEXT,
            activebackground="#388bfd", activeforeground="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat", bd=0, padx=18, pady=11,
            cursor="hand2", command=self._on_calibrate,
        )
        self._cal_btn.pack(side="left", expand=True, fill="x", padx=(0, 8))

        tk.Button(
            row2, text="✕  Quit",
            bg=C_BTN_Q, fg=C_BAD,
            activebackground=C_BAD, activeforeground="white",
            font=("Segoe UI", 11, "bold"),
            relief="flat", bd=0, padx=18, pady=11,
            cursor="hand2", command=self._quit,
        ).pack(side="right")

    def _build_stats_panel(self, parent: tk.Frame) -> None:
        """Build the right-hand stats panel with the three angle metrics."""

        def divider(top: int = 6, bottom: int = 4) -> None:
            tk.Frame(parent, bg=C_PANEL, height=top).pack()
            tk.Frame(parent, bg=C_BORDER, height=1).pack(fill="x", padx=10)
            tk.Frame(parent, bg=C_PANEL, height=bottom).pack()

        def section_title(text: str) -> None:
            tk.Label(parent, text=text, bg=C_PANEL, fg=C_DIM,
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14)

        # ── Title row (model name + accent bar) ───────────────────────────
        tk.Frame(parent, bg=C_PANEL, height=12).pack()
        tk.Label(parent, text=self.model.get_model_name().upper(),
                 bg=C_PANEL, fg=C_ACCENT,
                 font=("Segoe UI", 11, "bold")).pack(padx=14)
        tk.Frame(parent, bg=C_ACCENT, height=2).pack(fill="x", padx=10, pady=(4, 0))

        # ── Three posture metrics ─────────────────────────────────────────
        divider(6, 4)
        section_title("POSTURE ANGLES")
        tk.Frame(parent, bg=C_PANEL, height=4).pack()

        metrics = [
            ("neck",     "① Neck Inclination",  "°"),
            ("shoulder", "② Shoulder Tilt",     "°"),
            ("back",     "③ Back Lean",          "°"),
        ]

        # Dict: key → (val_var, val_lbl, badge_var, badge_lbl)
        self._metric_rows: dict = {}

        for key, title, unit in metrics:
            outer = tk.Frame(parent, bg=C_PANEL)
            outer.pack(fill="x", padx=14, pady=(0, 6))

            tk.Label(outer, text=title, bg=C_PANEL, fg=C_DIM,
                     font=("Segoe UI", 8)).pack(anchor="w")

            inner = tk.Frame(outer, bg=C_PANEL)
            inner.pack(fill="x")

            val_var = tk.StringVar(value="---")
            val_lbl = tk.Label(inner, textvariable=val_var,
                               bg=C_PANEL, fg=C_DIM,
                               font=("Segoe UI", 22, "bold"))
            val_lbl.pack(side="left")

            badge_var = tk.StringVar(value="")
            badge_lbl = tk.Label(inner, textvariable=badge_var,
                                 bg=C_PANEL, fg=C_DIM,
                                 font=("Segoe UI", 9, "bold"))
            badge_lbl.pack(side="right")

            self._metric_rows[key] = (val_var, val_lbl, badge_var, badge_lbl)

        # ── Overall status ────────────────────────────────────────────────
        divider()
        section_title("OVERALL STATUS")
        tk.Frame(parent, bg=C_PANEL, height=4).pack()

        self._status_var = tk.StringVar(value="---")
        self._status_lbl = tk.Label(
            parent, textvariable=self._status_var,
            bg=C_PANEL, fg=C_DIM, font=("Segoe UI", 28, "bold"),
        )
        self._status_lbl.pack(anchor="w", padx=14)

        self._position_var = tk.StringVar(value="Position: ---")
        tk.Label(parent, textvariable=self._position_var,
                 bg=C_PANEL, fg=C_DIM,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(0, 4))

        # ── Session statistics ────────────────────────────────────────────
        divider()
        section_title("SESSION")
        tk.Frame(parent, bg=C_PANEL, height=4).pack()

        self._score_var = tk.StringVar(value="Score: ---")
        self._score_lbl = tk.Label(parent, textvariable=self._score_var,
                                    bg=C_PANEL, fg=C_DIM,
                                    font=("Segoe UI", 13, "bold"))
        self._score_lbl.pack(anchor="w", padx=14)

        self._timer_var = tk.StringVar(value="Time:  00:00")
        tk.Label(parent, textvariable=self._timer_var,
                 bg=C_PANEL, fg=C_DIM,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(2, 4))

        # ── FPS counter (important for model comparison) ──────────────────
        divider()
        section_title("PERFORMANCE")
        tk.Frame(parent, bg=C_PANEL, height=4).pack()

        self._fps_var = tk.StringVar(value="FPS: ---")
        self._fps_lbl = tk.Label(parent, textvariable=self._fps_var,
                                  bg=C_PANEL, fg=C_DIM,
                                  font=("Segoe UI", 13, "bold"))
        self._fps_lbl.pack(anchor="w", padx=14, pady=(0, 8))

    # ── Main loop ─────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        """
        Single iteration of the application loop.  Scheduled via root.after().
        1. Grab frame
        2. Run model inference
        3. Handle calibration / monitoring state
        4. Compose display frame
        5. Update stats panel
        6. Reschedule itself
        """
        ret, frame = self._cap.read()
        if not ret:
            self.root.after(REFRESH_MS, self._loop)
            return

        # Mirror so left/right matches the user's own perspective
        frame = cv2.flip(frame, 1)

        # ── Model inference ───────────────────────────────────────────────
        keypoints = self.model.predict(frame)

        # ── Update FPS counter ────────────────────────────────────────────
        now = time.monotonic()
        self._frame_times.append(now)
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            self._fps = (len(self._frame_times) - 1) / span if span > 0 else 0.0
        else:
            self._fps = 0.0

        # ── Calibration: collect samples during countdown ─────────────────
        if self._state == self.S_CAL:
            elapsed   = time.monotonic() - self._cal_start
            remaining = CALIBRATION_SECS - elapsed

            if remaining <= 0:
                self._finish_calibration()
            else:
                if keypoints is not None:
                    sample = self._analyzer.collect_calibration_sample(keypoints)
                    if sample is not None:
                        self._cal_samples.append(sample)

                self._cal_btn.configure(
                    text=(f"⏳  Calibrating...  {remaining:.1f} s  "
                          f"({len(self._cal_samples)} samples)"),
                    bg="#1c3a5e",
                )

        # ── Monitoring: run posture analysis ─────────────────────────────
        if self._state == self.S_MON:
            if keypoints is not None:
                self._analysis = self._analyzer.analyze(keypoints)
            # Update tracker with current analysis + angle values
            self._tracker.update(
                self._analysis["overall"],
                self._analysis["posture_state"],
                neck_angle     = self._analysis.get("neck"),
                shoulder_angle = self._analysis.get("shoulder"),
                back_angle     = self._analysis.get("back"),
            )
            self._alerts.update(self._tracker.continuous_bad_duration)

        # ── Compose display frame ─────────────────────────────────────────
        # 1. Let the model draw its skeleton (may use all keypoints, not just 9)
        display = self.model.draw_skeleton(frame, keypoints)
        # 2. Overlay posture indicators + HUD
        display = self._draw_overlay(display, keypoints)
        # 3. Draw alert banner if active
        display = self._alerts.draw_alert(display)

        # ── Camera border flash on alert ──────────────────────────────────
        self._cam_border.configure(
            bg=C_BAD if self._alerts.alert_active else C_BORDER)

        # ── Convert BGR → RGB → PIL → ImageTk and render on canvas ───────
        rgb   = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        rgb   = cv2.resize(rgb, (DISPLAY_W, DISPLAY_H))
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._canvas.photo = photo   # keep reference to prevent GC
        self._canvas.create_image(0, 0, anchor="nw", image=photo)

        # ── Refresh stats panel ───────────────────────────────────────────
        self._refresh_stats()

        self.root.after(REFRESH_MS, self._loop)

    # ── Frame overlay ─────────────────────────────────────────────────────────

    def _draw_overlay(self, frame: np.ndarray,
                      keypoints: dict | None) -> np.ndarray:
        """
        Draw posture status indicators and HUD text on the camera frame.

        Idle        : instructional text at the bottom
        Calibrating : amber tint + countdown overlay
        Monitoring  : GOOD/BAD badge, angle visualizations, FPS
        """
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # ── Idle state ────────────────────────────────────────────────────
        if self._state == self.S_IDLE:
            _shadow_text(frame,
                         "Sit in best posture, then click  CALIBRATE",
                         (16, h - 18), font, 0.65, (200, 210, 60), 2)
            return frame

        # ── Calibrating state ─────────────────────────────────────────────
        if self._state == self.S_CAL:
            tint = frame.copy()
            cv2.rectangle(tint, (0, 0), (w, h), (30, 150, 255), cv2.FILLED)
            cv2.addWeighted(tint, 0.10, frame, 0.90, 0, frame)
            _shadow_text(frame, "CALIBRATING — hold perfectly still",
                         (16, h - 18), font, 0.70, (60, 200, 255), 2)
            return frame

        # ── Monitoring state ──────────────────────────────────────────────
        a = self._analysis

        def bad_color(is_bad: bool) -> tuple:
            """Red (BGR) if bad, green if good."""
            return (30, 30, 220) if is_bad else (30, 210, 30)

        # Neck lean line: shoulder-midpoint → ear-midpoint
        if keypoints is not None:
            from core.posture_analyzer import _get, _mid
            ear_mid = (_mid(_get(keypoints, "left_ear"),      _get(keypoints, "right_ear"))
                       or _get(keypoints, "left_ear") or _get(keypoints, "right_ear"))
            sho_mid = (_mid(_get(keypoints, "left_shoulder"), _get(keypoints, "right_shoulder"))
                       or _get(keypoints, "left_shoulder") or _get(keypoints, "right_shoulder"))

            if ear_mid and sho_mid:
                col = bad_color(a["neck_bad"])
                p1  = (int(sho_mid[0] * w), int(sho_mid[1] * h))
                p2  = (int(ear_mid[0]  * w), int(ear_mid[1]  * h))
                cv2.line(frame, p1, p2, col, 3, cv2.LINE_AA)
                if a["neck_bad"]:
                    # Draw vertical reference to show ideal alignment
                    length = abs(p1[1] - p2[1])
                    cv2.line(frame, p1, (p1[0], p1[1] - length),
                             (180, 180, 180), 1, cv2.LINE_AA)

        # Shoulder tilt line: extended across both shoulders
        if keypoints is not None:
            l_sho = _get(keypoints, "left_shoulder")
            r_sho = _get(keypoints, "right_shoulder")
            if l_sho and r_sho:
                col = bad_color(a["shoulder_bad"])
                dx  = r_sho[0] - l_sho[0]
                dy  = r_sho[1] - l_sho[1]
                ext = 0.15
                p1  = (int((l_sho[0] - dx * ext) * w),
                        int((l_sho[1] - dy * ext) * h))
                p2  = (int((r_sho[0] + dx * ext) * w),
                        int((r_sho[1] + dy * ext) * h))
                cv2.line(frame, p1, p2, col, 3, cv2.LINE_AA)

        # Back lean line: hip-midpoint → shoulder-midpoint
        if keypoints is not None:
            hip_mid = (_mid(_get(keypoints, "left_hip"), _get(keypoints, "right_hip"))
                       or _get(keypoints, "left_hip") or _get(keypoints, "right_hip"))
            if hip_mid and sho_mid:
                col = bad_color(a["back_bad"])
                p1  = (int(hip_mid[0] * w), int(hip_mid[1] * h))
                p2  = (int(sho_mid[0] * w), int(sho_mid[1] * h))
                cv2.line(frame, p1, p2, col, 3, cv2.LINE_AA)
                if a["back_bad"]:
                    length = abs(p1[1] - p2[1])
                    cv2.line(frame, p1, (p1[0], p1[1] - length),
                             (180, 180, 180), 1, cv2.LINE_AA)

        # GOOD / BAD badge — top-right corner
        status    = a.get("overall", "UNKNOWN")
        badge_col = {"GOOD": (30, 200, 30), "BAD": (30, 30, 220)}.get(
                        status, (80, 80, 80))
        (bw, bh), _ = cv2.getTextSize(f" {status} ", font, 1.0, 2)
        bx = w - bw - 22
        cv2.rectangle(frame, (bx - 10, 10), (bx + bw + 10, 10 + bh + 16),
                      badge_col, cv2.FILLED)
        cv2.putText(frame, f" {status} ", (bx, 10 + bh + 6),
                    font, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

        # Sitting / Standing label — top-left
        pos_label = a.get("posture_state", "unknown").capitalize()
        _shadow_text(frame, pos_label, (14, 34), font, 0.78,
                     (210, 200, 50), 2)

        # FPS — top-left below position
        _shadow_text(frame, f"FPS: {self._fps:.1f}", (14, 62), font,
                     0.58, (140, 210, 255), 1)

        return frame

    # ── Stats panel refresh ───────────────────────────────────────────────────

    def _refresh_stats(self) -> None:
        """Update all StringVar widgets in the right-hand stats panel."""
        a    = self._analysis
        live = self._state == self.S_MON

        # ── Three angle metrics ───────────────────────────────────────────
        for key in ("neck", "shoulder", "back"):
            val_var, val_lbl, badge_var, badge_lbl = self._metric_rows[key]
            val    = a.get(key)
            is_bad = a.get(f"{key}_bad", False)

            val_var.set(f"{val:.1f}°" if val is not None else "---")

            if not live or val is None:
                val_lbl.configure(fg=C_DIM)
                badge_var.set("")
            elif is_bad:
                val_lbl.configure(fg=C_BAD)
                badge_lbl.configure(fg=C_BAD)
                badge_var.set("⚠ BAD")
            else:
                val_lbl.configure(fg=C_GOOD)
                badge_lbl.configure(fg=C_GOOD)
                badge_var.set("✓ OK")

        # ── Overall status ────────────────────────────────────────────────
        status = a.get("overall", "UNKNOWN") if live else "---"
        self._status_var.set(status)
        self._status_lbl.configure(fg={
            "GOOD":    C_GOOD,
            "BAD":     C_BAD,
            "UNKNOWN": C_DIM,
            "---":     C_DIM,
        }.get(status, C_DIM))

        pos = a.get("posture_state", "unknown")
        self._position_var.set(f"Position: {pos.capitalize()}")

        # ── Session stats ─────────────────────────────────────────────────
        dur = int(self._tracker.get_session_duration())
        self._timer_var.set(f"Time:  {dur // 60:02d}:{dur % 60:02d}")

        score = self._tracker.get_posture_score()
        if score is not None:
            self._score_var.set(f"Score: {score:.0f}%")
            self._score_lbl.configure(fg=C_GOOD if score >= 70 else C_BAD)
        else:
            self._score_var.set("Score: ---")
            self._score_lbl.configure(fg=C_DIM)

        # ── FPS ───────────────────────────────────────────────────────────
        fps_color = (C_GOOD  if self._fps >= 20 else
                     C_WARN  if self._fps >= 10 else C_BAD)
        self._fps_var.set(f"FPS: {self._fps:.1f}")
        self._fps_lbl.configure(fg=fps_color)

    # ── Calibration ───────────────────────────────────────────────────────────

    def _on_calibrate(self) -> None:
        """Called when the user clicks the CALIBRATE button."""
        # Reset everything for a fresh calibration
        self._analyzer.baseline = None
        self._tracker           = SessionTracker(model_name=self.model.get_model_name())
        self._analysis          = _empty_analysis()
        self._cal_samples       = []
        self._cal_start         = time.monotonic()
        self._state             = self.S_CAL
        self._cal_btn.configure(
            text="⏳  Calibrating...",
            bg="#1c3a5e", state="disabled",
        )
        print("[Calibration] Started — hold your best posture.")

    def _finish_calibration(self) -> None:
        """Compute baseline from collected samples, transition to monitoring."""
        baseline = self._analyzer.compute_baseline_from_samples(self._cal_samples)
        if baseline is None:
            print("[Calibration] No valid samples — using built-in defaults.")
            baseline = {"neck": 12.0, "shoulder": 3.0, "back": 8.0}
        self._analyzer.set_baseline(baseline)
        self._state = self.S_MON
        self._cal_btn.configure(
            text="↺   RE-CALIBRATE",
            bg=C_BTN_CAL, state="normal",
        )
        print(f"[Calibration] Done — {len(self._cal_samples)} samples collected.")

    # ── Quit ──────────────────────────────────────────────────────────────────

    def _quit(self) -> None:
        """Save session log, print summary, release resources, close window."""
        print("[Dashboard] Shutting down ...")
        try:
            self._cap.release()
        except Exception:
            pass
        self._alerts.cleanup()
        # Save JSON session log (pass alert count from the alert system)
        self._tracker.finalize_and_save(alert_count=self._alerts.alert_count)
        self._tracker.print_summary()
        self.root.destroy()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _empty_analysis() -> dict:
    """Return a blank analysis dict (used before calibration is complete)."""
    return dict(
        neck=None, shoulder=None, back=None,
        posture_state="unknown",
        neck_bad=False, shoulder_bad=False, back_bad=False,
        overall="UNKNOWN",
    )
