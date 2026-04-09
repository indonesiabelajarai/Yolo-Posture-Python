"""
app.py
------
Tkinter GUI — Real-Time Posture & Kyphosis-Risk Analyzer.

Four injury-risk checks (all relative to your personal baseline):
  ① Neck Forward Lean  — forward head posture (FHP)
  ② Head Tilt L/R      — lateral cervical tilt
  ③ Shoulder Balance   — one shoulder higher than the other
  ④ Shoulder Shrug     — trapezius guarding / kyphosis signal

Layout
------
  ┌──────────────────────────────┬──────────────────────┐
  │  Live camera + skeleton      │  ① Neck Forward      │
  │                              │  ② Head Tilt         │
  │  GOOD / BAD badge on frame   │  ③ Shoulder Balance  │
  │  direction arrows drawn      │  ④ Shoulder Shrug    │
  │  for tilt / shrug            │  ─────────────────   │
  │                              │  Overall STATUS      │
  │                              │  ─────────────────   │
  │                              │  ⚠ Warnings list    │
  │                              │  ─────────────────   │
  │                              │  Score / Timer       │
  ├──────────────────────────────┴──────────────────────┤
  │  [CALIBRATE — sit straight & click]         [QUIT]  │
  └─────────────────────────────────────────────────────┘
"""

import time
import sys
import math
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

from posture_analyzer import (
    PostureAnalyzer,
    LEFT_EAR, RIGHT_EAR, LEFT_EYE, RIGHT_EYE,
    LEFT_SHOULDER, RIGHT_SHOULDER,
    _get, _mid,
)
from tracker import SessionTracker
from alerts import AlertSystem

# ── Configuration ──────────────────────────────────────────────────────────
MODEL_PATH       = "yolov8n-pose.pt"
CAMERA_INDEX     = 0
DETECTION_CONF   = 0.50
DISPLAY_W        = 960
DISPLAY_H        = 540
CALIBRATION_SECS = 3
REFRESH_MS       = 33     # ~30 fps

# ── Colour palette (dark GitHub-style) ─────────────────────────────────────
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


# ── Best-person keypoint extraction ────────────────────────────────────────

def _best_kps(results):
    r = results[0]
    if r.keypoints is None or len(r.keypoints.data) == 0:
        return None
    idx = (int(r.boxes.conf.argmax())
           if r.boxes is not None and len(r.boxes.conf) > 0 else 0)
    return r.keypoints.data[idx].cpu().numpy()


# ── Main application ────────────────────────────────────────────────────────

class PostureApp:
    S_IDLE  = "idle"
    S_CAL   = "calibrating"
    S_MON   = "monitoring"

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Posture Analyzer — Kyphosis & Neck Risk Monitor")
        root.configure(bg=C_BG)
        root.resizable(False, False)

        self._state       = self.S_IDLE
        self._cal_samples = []
        self._cal_start   = 0.0
        self._kps         = None    # latest raw keypoints (for frame drawing)

        self._analysis = dict(
            neck=None, head_tilt=None, shoulder=None, shrug=None,
            posture_state="unknown",
            neck_bad=False, head_tilt_bad=False,
            shoulder_bad=False, shrug_bad=False,
            shoulder_direction=None, head_tilt_direction=None,
            overall="UNKNOWN", warnings=[],
        )

        # ── Modules ────────────────────────────────────────────────────
        self._analyzer = PostureAnalyzer()
        self._tracker  = SessionTracker()
        self._alerts   = AlertSystem()

        # ── GPU ─────────────────────────────────────────────────────────
        try:
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            name = torch.cuda.get_device_name(0) if self._device == "cuda" else "CPU"
            print(f"[Init] Device: {name}")
        except ImportError:
            self._device = "cpu"

        # ── Model ───────────────────────────────────────────────────────
        print(f"[Init] Loading {MODEL_PATH} ...")
        self._model = YOLO(MODEL_PATH)
        print("[Init] Model ready.")

        # ── Camera ──────────────────────────────────────────────────────
        self._cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self._cap.isOpened():
            print(f"[Error] Cannot open camera {CAMERA_INDEX}.")
            sys.exit(1)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        print("[Init] Camera ready.")

        self._build_ui()
        root.bind("<q>", lambda _: self._quit())
        root.bind("<Q>", lambda _: self._quit())
        root.protocol("WM_DELETE_WINDOW", self._quit)
        root.after(200, self._loop)

    # ── UI construction ─────────────────────────────────────────────────────

    def _build_ui(self):
        # Row 1 — camera + stats panel
        row1 = tk.Frame(self.root, bg=C_BG)
        row1.pack(fill="both", expand=True, padx=12, pady=(12, 6))

        # Camera canvas inside a coloured border frame
        self._cam_border = tk.Frame(row1, bg=C_BORDER, bd=0)
        self._cam_border.pack(side="left", padx=(0, 10))
        self._canvas = tk.Canvas(
            self._cam_border,
            width=DISPLAY_W, height=DISPLAY_H,
            bg="#000000", highlightthickness=0,
        )
        self._canvas.pack(padx=2, pady=2)

        # Stats panel
        panel = tk.Frame(row1, bg=C_PANEL, width=280)
        panel.pack(side="left", fill="y")
        panel.pack_propagate(False)
        self._build_stats_panel(panel)

        # Row 2 — buttons
        row2 = tk.Frame(self.root, bg=C_BG)
        row2.pack(fill="x", padx=12, pady=(0, 12))

        self._cal_btn = tk.Button(
            row2,
            text="▶   Sit straight in best posture, then click here to CALIBRATE",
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

    def _build_stats_panel(self, parent: tk.Frame):
        """Build the right-hand stats panel with all four metrics."""

        def divider(top=6, bottom=4):
            tk.Frame(parent, bg=C_PANEL, height=top).pack()
            tk.Frame(parent, bg=C_BORDER, height=1).pack(fill="x", padx=10)
            tk.Frame(parent, bg=C_PANEL, height=bottom).pack()

        def section_title(text):
            tk.Label(parent, text=text, bg=C_PANEL, fg=C_DIM,
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14)

        # Title
        tk.Frame(parent, bg=C_PANEL, height=12).pack()
        tk.Label(parent, text="POSTURE ANALYZER", bg=C_PANEL,
                 fg=C_ACCENT, font=("Segoe UI", 11, "bold")).pack(padx=14)
        tk.Frame(parent, bg=C_ACCENT, height=2).pack(fill="x", padx=10, pady=(4, 0))

        # ── Four metrics ──────────────────────────────────────────────
        divider(6, 4)
        section_title("INJURY-RISK CHECKS")
        tk.Frame(parent, bg=C_PANEL, height=4).pack()

        # Metric definitions: (attribute_key, display_title, unit)
        metrics = [
            ("neck",      "① Neck Forward Lean",  "°"),
            ("head_tilt", "② Head Tilt L / R",    "°"),
            ("shoulder",  "③ Shoulder Balance",   "°"),
            ("shrug",     "④ Shoulder Shrug",      ""),
        ]

        self._metric_rows = {}   # key → (val_var, sub_var, val_lbl, badge_var, badge_lbl)

        for key, title, unit in metrics:
            outer = tk.Frame(parent, bg=C_PANEL)
            outer.pack(fill="x", padx=14, pady=(0, 6))

            tk.Label(outer, text=title, bg=C_PANEL, fg=C_DIM,
                     font=("Segoe UI", 8)).pack(anchor="w")

            inner = tk.Frame(outer, bg=C_PANEL)
            inner.pack(fill="x")

            val_var = tk.StringVar(value="---")
            val_lbl = tk.Label(inner, textvariable=val_var, bg=C_PANEL,
                               fg=C_DIM, font=("Segoe UI", 19, "bold"))
            val_lbl.pack(side="left")

            # Sub-label (direction hint: "→ RIGHT", "← LEFT HIGH", etc.)
            sub_var = tk.StringVar(value="")
            sub_lbl = tk.Label(inner, textvariable=sub_var, bg=C_PANEL,
                               fg=C_DIM, font=("Segoe UI", 8))
            sub_lbl.pack(side="left", padx=(4, 0))

            badge_var = tk.StringVar(value="")
            badge_lbl = tk.Label(inner, textvariable=badge_var, bg=C_PANEL,
                                 fg=C_DIM, font=("Segoe UI", 8, "bold"))
            badge_lbl.pack(side="right")

            self._metric_rows[key] = (val_var, sub_var, val_lbl, badge_var, badge_lbl)

        # ── Overall status ────────────────────────────────────────────
        divider()
        section_title("OVERALL STATUS")
        tk.Frame(parent, bg=C_PANEL, height=4).pack()

        self._status_var = tk.StringVar(value="---")
        self._status_lbl = tk.Label(
            parent, textvariable=self._status_var, bg=C_PANEL,
            fg=C_DIM, font=("Segoe UI", 28, "bold"),
        )
        self._status_lbl.pack(anchor="w", padx=14)

        self._position_var = tk.StringVar(value="Position: ---")
        tk.Label(parent, textvariable=self._position_var, bg=C_PANEL,
                 fg=C_DIM, font=("Segoe UI", 9)).pack(anchor="w", padx=14, pady=(0, 4))

        # ── Warnings list ─────────────────────────────────────────────
        divider()
        section_title("WARNINGS")
        tk.Frame(parent, bg=C_PANEL, height=4).pack()

        self._warn_vars = []
        for _ in range(4):
            v = tk.StringVar(value="")
            lbl = tk.Label(parent, textvariable=v, bg=C_PANEL, fg=C_WARN,
                           font=("Segoe UI", 8), justify="left", wraplength=255,
                           anchor="w")
            lbl.pack(fill="x", padx=14, pady=1)
            self._warn_vars.append((v, lbl))

        # ── Session stats ─────────────────────────────────────────────
        divider()
        section_title("SESSION")
        tk.Frame(parent, bg=C_PANEL, height=4).pack()

        self._score_var = tk.StringVar(value="Score: ---")
        self._score_lbl = tk.Label(parent, textvariable=self._score_var,
                                    bg=C_PANEL, fg=C_DIM,
                                    font=("Segoe UI", 13, "bold"))
        self._score_lbl.pack(anchor="w", padx=14)

        self._timer_var = tk.StringVar(value="Time: 00:00")
        tk.Label(parent, textvariable=self._timer_var, bg=C_PANEL,
                 fg=C_DIM, font=("Segoe UI", 9)).pack(
            anchor="w", padx=14, pady=(2, 8))

    # ── Main loop ────────────────────────────────────────────────────────────

    def _loop(self):
        ret, frame = self._cap.read()
        if not ret:
            self.root.after(REFRESH_MS, self._loop)
            return

        frame = cv2.flip(frame, 1)

        # YOLOv8 inference
        results = self._model(frame, verbose=False,
                              conf=DETECTION_CONF, device=self._device)
        kps = _best_kps(results)
        self._kps = kps

        # ── Calibration countdown ─────────────────────────────────────
        if self._state == self.S_CAL:
            elapsed   = time.monotonic() - self._cal_start
            remaining = CALIBRATION_SECS - elapsed
            if remaining <= 0:
                self._finish_calibration()
            else:
                if kps is not None:
                    s = self._analyzer.collect_calibration_sample(kps)
                    if s:
                        self._cal_samples.append(s)
                self._cal_btn.configure(
                    text=f"⏳  Calibrating... {remaining:.1f} s  "
                         f"({len(self._cal_samples)} samples)",
                    bg="#1c3a5e",
                )

        # ── Posture analysis ──────────────────────────────────────────
        if self._state == self.S_MON:
            if kps is not None:
                self._analysis = self._analyzer.analyze(kps)
            self._tracker.update(
                self._analysis["overall"],
                self._analysis["posture_state"],
            )
            self._alerts.update(self._tracker.continuous_bad_duration)

        # ── Render ────────────────────────────────────────────────────
        has_person = (results[0].keypoints is not None
                      and len(results[0].keypoints.data) > 0)
        display = (results[0].plot(conf=False, labels=False, boxes=False)
                   if has_person else frame.copy())

        display = self._draw_overlay(display, kps)

        # BGR → RGB → PIL → ImageTk
        rgb   = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        rgb   = cv2.resize(rgb, (DISPLAY_W, DISPLAY_H))
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._canvas.photo = photo
        self._canvas.create_image(0, 0, anchor="nw", image=photo)

        # Alert: pulse camera border red
        self._cam_border.configure(
            bg=C_BAD if self._alerts.alert_active else C_BORDER)

        self._refresh_stats()
        self.root.after(REFRESH_MS, self._loop)

    # ── Frame overlay ────────────────────────────────────────────────────────

    def _draw_overlay(self, frame: np.ndarray, kps) -> np.ndarray:
        """
        Draw visual posture indicators on top of the YOLOv8 skeleton:

        Idle        : instructional text
        Calibrating : amber tint + countdown text
        Monitoring  : GOOD/BAD badge, shoulder tilt line, neck lean line,
                      head tilt arc, shrug indicator, per-warning labels
        """
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        if self._state == self.S_IDLE:
            _shadow_text(frame,
                         "Sit in your best posture, then click  CALIBRATE",
                         (16, h - 18), font, 0.68, (200, 210, 60), 2)
            return frame

        if self._state == self.S_CAL:
            tint = frame.copy()
            cv2.rectangle(tint, (0, 0), (w, h), (30, 150, 255), cv2.FILLED)
            cv2.addWeighted(tint, 0.10, frame, 0.90, 0, frame)
            _shadow_text(frame, "CALIBRATING — hold perfectly still",
                         (16, h - 18), font, 0.72, (60, 200, 255), 2)
            return frame

        # ── Monitoring visual indicators ──────────────────────────────
        a = self._analysis

        # Colour helpers
        def c(bad): return (30, 30, 220) if bad else (30, 200, 30)

        # ── Draw shoulder tilt line ───────────────────────────────────
        if kps is not None:
            l_sho = _get(kps, LEFT_SHOULDER)
            r_sho = _get(kps, RIGHT_SHOULDER)
            if l_sho and r_sho:
                color = c(a['shoulder_bad'])
                # Extend the shoulder line slightly beyond the joints
                dx = r_sho[0] - l_sho[0]
                dy = r_sho[1] - l_sho[1]
                ext = 0.18   # extend 18% beyond each shoulder
                p1 = (int(l_sho[0] - dx * ext), int(l_sho[1] - dy * ext))
                p2 = (int(r_sho[0] + dx * ext), int(r_sho[1] + dy * ext))
                cv2.line(frame, p1, p2, color, 3, cv2.LINE_AA)
                # Tilt direction arrows at endpoints
                if a['shoulder_bad']:
                    if a['shoulder_direction'] == 'left_high':
                        cv2.arrowedLine(frame,
                                        (int(l_sho[0]), int(l_sho[1])),
                                        (int(l_sho[0]), int(l_sho[1]) - 22),
                                        color, 2, cv2.LINE_AA, tipLength=0.5)
                    elif a['shoulder_direction'] == 'right_high':
                        cv2.arrowedLine(frame,
                                        (int(r_sho[0]), int(r_sho[1])),
                                        (int(r_sho[0]), int(r_sho[1]) - 22),
                                        color, 2, cv2.LINE_AA, tipLength=0.5)

        # ── Draw neck lean line ───────────────────────────────────────
        if kps is not None:
            ear_mid = (_mid(_get(kps, LEFT_EAR), _get(kps, RIGHT_EAR))
                       or _get(kps, LEFT_EAR) or _get(kps, RIGHT_EAR))
            sho_mid = (_mid(_get(kps, LEFT_SHOULDER), _get(kps, RIGHT_SHOULDER))
                       or _get(kps, LEFT_SHOULDER) or _get(kps, RIGHT_SHOULDER))
            if ear_mid and sho_mid:
                color = c(a['neck_bad'])
                cv2.line(frame,
                         (int(sho_mid[0]), int(sho_mid[1])),
                         (int(ear_mid[0]),  int(ear_mid[1])),
                         color, 3, cv2.LINE_AA)
                if a['neck_bad']:
                    # Vertical reference line in dim white to show ideal
                    cv2.line(frame,
                             (int(sho_mid[0]), int(sho_mid[1])),
                             (int(sho_mid[0]), int(sho_mid[1] - abs(sho_mid[1] - ear_mid[1]))),
                             (180, 180, 180), 1, cv2.LINE_AA)

        # ── Draw head tilt arc / indicator ───────────────────────────
        if kps is not None:
            l_ear = _get(kps, LEFT_EAR) or _get(kps, LEFT_EYE)
            r_ear = _get(kps, RIGHT_EAR) or _get(kps, RIGHT_EYE)
            if l_ear and r_ear:
                color = c(a['head_tilt_bad'])
                cv2.line(frame,
                         (int(l_ear[0]), int(l_ear[1])),
                         (int(r_ear[0]), int(r_ear[1])),
                         color, 2, cv2.LINE_AA)
                if a['head_tilt_bad']:
                    # Arrow pointing toward the lower ear
                    mid = _mid(l_ear, r_ear)
                    if a['head_tilt_direction'] == 'right' and mid:
                        cv2.arrowedLine(frame,
                                        (int(mid[0]), int(mid[1])),
                                        (int(r_ear[0]), int(r_ear[1])),
                                        color, 2, cv2.LINE_AA, tipLength=0.3)
                    elif a['head_tilt_direction'] == 'left' and mid:
                        cv2.arrowedLine(frame,
                                        (int(mid[0]), int(mid[1])),
                                        (int(l_ear[0]), int(l_ear[1])),
                                        color, 2, cv2.LINE_AA, tipLength=0.3)

        # ── Shrug indicator (↕ arrows near each shoulder) ────────────
        if a['shrug_bad'] and kps is not None:
            l_sho = _get(kps, LEFT_SHOULDER)
            r_sho = _get(kps, RIGHT_SHOULDER)
            shrug_col = (30, 30, 220)
            for pt in [p for p in [l_sho, r_sho] if p]:
                tip = (int(pt[0]), int(pt[1]) - 30)
                cv2.arrowedLine(frame, (int(pt[0]), int(pt[1]) + 5),
                                tip, shrug_col, 2, cv2.LINE_AA, tipLength=0.4)

        # ── GOOD / BAD badge — top-right ─────────────────────────────
        status = a.get("overall", "UNKNOWN")
        badge_col = {
            "GOOD":    (30, 200,  30),
            "BAD":     (30,  30, 220),
            "UNKNOWN": (80,  80,  80),
        }.get(status, (80, 80, 80))
        (bw, bh), _ = cv2.getTextSize(f" {status} ", font, 1.05, 2)
        bx = w - bw - 20
        by = 18
        cv2.rectangle(frame,
                      (bx - 10, by - bh - 8), (bx + bw + 10, by + 10),
                      badge_col, cv2.FILLED)
        cv2.putText(frame, f" {status} ", (bx, by),
                    font, 1.05, (255, 255, 255), 2, cv2.LINE_AA)

        # ── Sitting / Standing label — top-left ──────────────────────
        pos = a.get("posture_state", "unknown").capitalize()
        _shadow_text(frame, pos, (14, 36), font, 0.80, (210, 200, 50), 2)

        # ── Inline warning tags near problem areas ────────────────────
        warnings = a.get("warnings", [])
        for i, warn in enumerate(warnings[:3]):
            short = _shorten_warning(warn)
            _shadow_text(frame, f"⚠ {short}",
                         (14, h - 22 - i * 26), font, 0.55, (80, 120, 255), 1)

        # ── Alert flash ───────────────────────────────────────────────
        if self._alerts.alert_active:
            flash = frame.copy()
            cv2.rectangle(flash, (0, 0), (w - 1, h - 1), (0, 0, 200), 22)
            cv2.addWeighted(flash, 0.55, frame, 0.45, 0, frame)
            _shadow_text(frame, "! FIX YOUR POSTURE !",
                         (w // 2, h - 18), font, 0.90, (80, 80, 255), 2,
                         center=True)

        return frame

    # ── Stats panel refresh ──────────────────────────────────────────────────

    def _refresh_stats(self):
        a    = self._analysis
        live = self._state == self.S_MON

        # ── Metrics ──────────────────────────────────────────────────
        metric_info = {
            "neck":      (a.get("neck"),      a.get("neck_bad",     False), None,                          "°"),
            "head_tilt": (a.get("head_tilt"), a.get("head_tilt_bad",False), a.get("head_tilt_direction"),  "°"),
            "shoulder":  (a.get("shoulder"),  a.get("shoulder_bad", False), a.get("shoulder_direction"),   "°"),
            "shrug":     (a.get("shrug"),     a.get("shrug_bad",    False), None,                          ""),
        }

        for key, (val, is_bad, direction, unit) in metric_info.items():
            val_var, sub_var, val_lbl, badge_var, badge_lbl = self._metric_rows[key]

            # Value text
            if val is not None:
                if key == "shrug":
                    val_var.set(f"{val:.2f}")
                else:
                    val_var.set(f"{abs(val):.1f}{unit}")
            else:
                val_var.set("---")

            # Sub-label (direction)
            sub_var.set(_direction_label(key, direction, val))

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

        # ── Overall status ────────────────────────────────────────────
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

        # ── Warnings list ─────────────────────────────────────────────
        warnings = a.get("warnings", []) if live else []
        for i, (v, lbl) in enumerate(self._warn_vars):
            if i < len(warnings):
                v.set(f"⚠  {warnings[i]}")
                lbl.configure(fg=C_WARN)
            else:
                v.set("✓  No issue" if live and i == 0 and not warnings else "")

        # ── Session ───────────────────────────────────────────────────
        dur = int(self._tracker.get_session_duration())
        self._timer_var.set(f"Time: {dur // 60:02d}:{dur % 60:02d}")

        score = self._tracker.get_posture_score()
        if score is not None:
            self._score_var.set(f"Score: {score:.0f}%")
            self._score_lbl.configure(fg=C_GOOD if score >= 70 else C_BAD)
        else:
            self._score_var.set("Score: ---")
            self._score_lbl.configure(fg=C_DIM)

    # ── Calibration ─────────────────────────────────────────────────────────

    def _on_calibrate(self):
        self._analyzer.baseline = None
        self._tracker           = SessionTracker()
        self._cal_samples       = []
        self._cal_start         = time.monotonic()
        self._state             = self.S_CAL
        self._cal_btn.configure(text="⏳  Calibrating...",
                                 bg="#1c3a5e", state="disabled")
        print("[Calibration] Started — hold your best posture.")

    def _finish_calibration(self):
        baseline = self._analyzer.compute_baseline_from_samples(self._cal_samples)
        if baseline is None:
            print("[Calibration] No valid samples — using built-in defaults.")
            baseline = {"neck": 12.0, "head_tilt": 0.0,
                        "shoulder": 0.0, "shrug": 0.45}
        self._analyzer.set_baseline(baseline)
        self._state = self.S_MON
        self._cal_btn.configure(text="↺   RE-CALIBRATE",
                                 bg=C_BTN_CAL, state="normal")
        print(f"[Calibration] Done — {len(self._cal_samples)} samples.")

    # ── Quit ────────────────────────────────────────────────────────────────

    def _quit(self):
        print("[App] Shutting down...")
        try:
            self._cap.release()
        except Exception:
            pass
        self._alerts.cleanup()
        self._tracker.print_summary()
        self.root.destroy()


# ── Helpers ──────────────────────────────────────────────────────────────────

def _shadow_text(frame, text, pos, font, scale, color, thick, center=False):
    """Draw text with a 1-pixel dark shadow for readability on any background."""
    (tw, _), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = pos
    if center:
        x -= tw // 2
    cv2.putText(frame, text, (x + 1, y + 1), font, scale,
                (10, 10, 10), thick + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


def _direction_label(key: str, direction, val) -> str:
    """Return a concise direction sub-label for the stats panel."""
    if direction is None or val is None:
        return ""
    if key == "head_tilt":
        return {"right": "→ tilting right", "left": "← tilting left",
                "level": ""}.get(direction, "")
    if key == "shoulder":
        return {"left_high":  "↑ left shoulder high",
                "right_high": "↑ right shoulder high",
                "level": ""}.get(direction, "")
    return ""


def _shorten_warning(warn: str) -> str:
    """Keep only the first clause of a warning string (before the parenthesis)."""
    return warn.split("(")[0].strip()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    PostureApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
