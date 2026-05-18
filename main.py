"""
main.py
-------
Entry point for the multi-model posture analyzer.

Flow
----
1. Show a model-selector window (tkinter) with three buttons.
2. The user picks YOLOv8 / MoveNet Lightning / BlazePose.
3. The selected model is instantiated and load_model() is called.
4. The main PostureApp dashboard is launched.
5. On quit, the session JSON log is saved to data/session_logs/.

Usage
-----
    python main.py

Press Q or close the window to end the session and save the log.
"""

from __future__ import annotations

import sys
import os

# ── Ensure the project root is always on sys.path regardless of cwd ──────────
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import tkinter as tk
from tkinter import font as tkfont


# ── Colour palette (matches the dashboard theme) ─────────────────────────────
C_BG      = "#0d1117"
C_PANEL   = "#161b22"
C_BORDER  = "#30363d"
C_TEXT    = "#e6edf3"
C_DIM     = "#8b949e"
C_ACCENT  = "#1f6feb"
C_BTN_Y   = "#1f6feb"   # YOLOv8  — blue
C_BTN_M   = "#2ea043"   # MoveNet — green
C_BTN_B   = "#8957e5"   # BlazePose — purple


# ── Model-selector window ─────────────────────────────────────────────────────

def show_model_selector() -> str | None:
    """
    Display a small tkinter window with three model-choice buttons.

    Returns
    -------
    str  — one of 'yolov8' | 'movenet' | 'blazepose'
    None — if the user closed the window without choosing
    """
    chosen: list[str | None] = [None]   # mutable container for the callback

    root = tk.Tk()
    root.title("Posture Analyzer — Select Model")
    root.configure(bg=C_BG)
    root.resizable(False, False)

    # ── Centre the window on screen ───────────────────────────────────────
    root.update_idletasks()
    w, h = 460, 320
    sx   = (root.winfo_screenwidth()  - w) // 2
    sy   = (root.winfo_screenheight() - h) // 2
    root.geometry(f"{w}x{h}+{sx}+{sy}")

    # ── Header ────────────────────────────────────────────────────────────
    tk.Frame(root, bg=C_BG, height=20).pack()
    tk.Label(root, text="POSTURE ANALYZER", bg=C_BG,
             fg=C_ACCENT, font=("Segoe UI", 16, "bold")).pack()
    tk.Label(root, text="Academic Research Edition — Select Pose Model",
             bg=C_BG, fg=C_DIM,
             font=("Segoe UI", 9)).pack(pady=(4, 0))
    tk.Frame(root, bg=C_ACCENT, height=2).pack(fill="x", padx=30, pady=(10, 0))

    # ── Model buttons ─────────────────────────────────────────────────────
    btn_frame = tk.Frame(root, bg=C_BG)
    btn_frame.pack(expand=True, padx=30, pady=10)

    def make_button(label: str, sub: str, color: str, key: str) -> None:
        """Create a labelled model-choice button."""
        frm = tk.Frame(btn_frame, bg=color, bd=0)
        frm.pack(fill="x", pady=5)

        def on_click():
            chosen[0] = key
            root.destroy()

        inner = tk.Frame(frm, bg=color, padx=16, pady=10)
        inner.pack(fill="x")
        inner.bind("<Button-1>", lambda _: on_click())

        tk.Label(inner, text=label, bg=color, fg="white",
                 font=("Segoe UI", 12, "bold"),
                 cursor="hand2").pack(anchor="w")
        tk.Label(inner, text=sub, bg=color, fg="#cce0ff",
                 font=("Segoe UI", 8),
                 cursor="hand2").pack(anchor="w")

        # Make the whole frame clickable
        frm.bind("<Button-1>",   lambda _: on_click())
        for child in inner.winfo_children():
            child.bind("<Button-1>", lambda _: on_click())

    make_button(
        "YOLOv8n-Pose",
        "Ultralytics · CUDA-accelerated · ~30-120 FPS",
        C_BTN_Y, "yolov8",
    )
    make_button(
        "MoveNet Lightning",
        "TensorFlow Lite · CPU-optimised · ~15-60 FPS",
        C_BTN_M, "movenet",
    )
    make_button(
        "BlazePose",
        "MediaPipe · 33 landmarks · ~15-40 FPS",
        C_BTN_B, "blazepose",
    )

    # ── Footer ────────────────────────────────────────────────────────────
    tk.Label(root, text="Session logs saved automatically to data/session_logs/",
             bg=C_BG, fg=C_DIM, font=("Segoe UI", 7)).pack(pady=(0, 10))

    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()

    return chosen[0]


# ── Model factory ─────────────────────────────────────────────────────────────

def create_and_load_model(choice: str):
    """
    Instantiate and load the model corresponding to *choice*.

    Parameters
    ----------
    choice : 'yolov8' | 'movenet' | 'blazepose'

    Returns
    -------
    A fully loaded BaseModel subclass instance.
    """
    if choice == "yolov8":
        from models.yolov8_model import YOLOv8Model
        model = YOLOv8Model(model_path="yolov8n-pose.pt", conf=0.50)

    elif choice == "movenet":
        from models.movenet_model import MoveNetModel
        model = MoveNetModel()

    elif choice == "blazepose":
        from models.blazepose_model import BlazePoseModel
        model = BlazePoseModel(
            model_complexity=1,
            min_det_conf=0.70,
            min_track_conf=0.70,
        )
    else:
        raise ValueError(f"Unknown model choice: {choice!r}")

    print(f"\n[Init] Loading model: {model.get_model_name()} ...")
    model.load_model()
    print(f"[Init] {model.get_model_name()} ready.\n")
    return model


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 56)
    print("   Posture Analyzer - Multi-Model Research Edition")
    print("   YOLOv8 / MoveNet Lightning / BlazePose")
    print("=" * 56)

    # ── Step 1: model selection ───────────────────────────────────────────
    choice = show_model_selector()
    if choice is None:
        print("[Main] No model selected — exiting.")
        sys.exit(0)

    print(f"[Main] Selected: {choice}")

    # ── Step 2: load the chosen model ─────────────────────────────────────
    try:
        model = create_and_load_model(choice)
    except Exception as exc:
        print(f"[Main] Failed to load model: {exc}")
        sys.exit(1)

    # ── Step 3: launch the dashboard ──────────────────────────────────────
    from ui.dashboard import PostureApp

    root = tk.Tk()
    PostureApp(root, model)
    root.mainloop()

    print("[Main] Session ended.")


if __name__ == "__main__":
    main()
