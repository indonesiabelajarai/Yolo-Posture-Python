"""
main.py
-------
Real-Time Posture Analyzer — entry point.

Pipeline per frame
  1. Capture frame from webcam (mirrored for natural feel)
  2. Run YOLOv8n-Pose inference (GPU when available)
  3. Extract the highest-confidence person's keypoints
  4. Compute posture angles via PostureAnalyzer
  5. Update SessionTracker and AlertSystem
  6. Render YOLOv8 skeleton + HUD overlay
  7. Show the final frame in an OpenCV window

Press Q at any time to quit and print the session summary.
"""

import sys
import time
import cv2
import numpy as np
from ultralytics import YOLO

from posture_analyzer import PostureAnalyzer
from tracker import SessionTracker
from alerts import AlertSystem

# ── Configuration ──────────────────────────────────────────────────────────────
MODEL_PATH          = "yolov8n-pose.pt"   # downloaded automatically on first run
CAMERA_INDEX        = 0                   # change if your webcam is on a different index
CAPTURE_WIDTH       = 1280
CAPTURE_HEIGHT      = 720
DETECTION_CONF      = 0.50                # YOLO box-detection threshold
CALIBRATION_SECS    = 3                   # seconds to hold good posture at startup
WINDOW_TITLE        = "Posture Analyzer"


# ── Utility: pick the best detected person ─────────────────────────────────────

def _best_person_keypoints(results):
    """
    From a YOLOv8 result, return the keypoint array (shape 17×3) of the
    person with the highest detection confidence.

    Returns None if no person was detected.
    """
    r = results[0]
    if r.keypoints is None or len(r.keypoints.data) == 0:
        return None

    # r.boxes.conf contains the confidence for each detected box
    if r.boxes is not None and len(r.boxes.conf) > 0:
        best_idx = int(r.boxes.conf.argmax())
    else:
        best_idx = 0

    return r.keypoints.data[best_idx].cpu().numpy()   # shape: (17, 3)


# ── Calibration phase ──────────────────────────────────────────────────────────

def run_calibration(cap, model, analyzer: PostureAnalyzer, device: str) -> bool:
    """
    Show a live countdown and collect posture samples for CALIBRATION_SECS seconds.

    The user must sit in their best posture during this window.
    Sets the baseline on *analyzer* and returns True on success, False if aborted.
    """
    print(f"\n[Calibration] Sit in your BEST posture and hold for {CALIBRATION_SECS} s.")
    samples   = []
    start     = time.monotonic()

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame   = cv2.flip(frame, 1)
        elapsed = time.monotonic() - start
        remain  = CALIBRATION_SECS - elapsed

        if remain <= 0:
            break

        # ── Inference during calibration ───────────────────────────────────
        results = model(frame, verbose=False, conf=DETECTION_CONF, device=device)
        kps     = _best_person_keypoints(results)

        if kps is not None:
            sample = analyzer.collect_calibration_sample(kps)
            if sample is not None:
                samples.append(sample)

        # ── Draw skeleton if available ─────────────────────────────────────
        has_person = (results[0].keypoints is not None
                      and len(results[0].keypoints.data) > 0)
        display = results[0].plot(conf=False, labels=False, boxes=False) \
                  if has_person else frame.copy()

        # ── Calibration overlay ────────────────────────────────────────────
        display = _draw_calibration_overlay(display, remain, len(samples))

        cv2.imshow(WINDOW_TITLE, display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[Calibration] Aborted by user.")
            return False

    # ── Compute baseline ───────────────────────────────────────────────────
    baseline = analyzer.compute_baseline_from_samples(samples)

    if baseline is None:
        print("[Calibration] Warning: no valid samples — using built-in defaults.")
        baseline = {'neck': 12.0, 'shoulder': 5.0, 'torso': 8.0}

    analyzer.set_baseline(baseline)
    print(f"[Calibration] Done — {len(samples)} samples collected.\n")
    return True


def _draw_calibration_overlay(frame: np.ndarray, remain: float,
                               n_samples: int) -> np.ndarray:
    """
    Draw a semi-transparent dark veil + calibration instructions on *frame*.
    """
    h, w = frame.shape[:2]

    # Dark veil
    veil = frame.copy()
    cv2.rectangle(veil, (0, 0), (w, h), (0, 0, 0), cv2.FILLED)
    cv2.addWeighted(veil, 0.45, frame, 0.55, 0, frame)

    lines = [
        ("CALIBRATION",                    1.15, (255, 215,  50), 2),
        ("Sit in your BEST posture",        0.72, (220, 220, 220), 1),
        (f"Hold still ...  {remain:.1f} s", 0.78, ( 80, 210, 255), 2),
        (f"Samples captured: {n_samples}",  0.58, (140, 210, 140), 1),
    ]

    cy = h // 2 - 90
    font = cv2.FONT_HERSHEY_SIMPLEX

    for text, scale, color, thick in lines:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        cv2.putText(frame, text, ((w - tw) // 2, cy), font, scale,
                    color, thick, cv2.LINE_AA)
        cy += int(th * 2.8)

    return frame


# ── HUD rendering ──────────────────────────────────────────────────────────────

def _draw_hud(frame: np.ndarray, analysis: dict,
              tracker: SessionTracker) -> np.ndarray:
    """
    Render the heads-up display panel on the top-left of *frame*.

    Panel contents (top to bottom):
      Line 1 : POSTURE STATUS  (GOOD / BAD / UNKNOWN) — large, colour-coded
      Line 2 : Position        (Sitting / Standing)
      Line 3 : Neck angle      (colour-coded red when bad)
      Line 4 : Shoulder tilt   (colour-coded red when bad)
      Line 5 : Torso lean      (colour-coded red when bad)
      Line 6 : Session timer
      Line 7 : Posture score %
    """
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # ── Panel background ────────────────────────────────────────────────────
    panel_x2, panel_y2 = 320, 220
    bg = frame.copy()
    cv2.rectangle(bg, (0, 0), (panel_x2, panel_y2), (15, 15, 15), cv2.FILLED)
    cv2.addWeighted(bg, 0.55, frame, 0.45, 0, frame)
    cv2.rectangle(frame, (0, 0), (panel_x2, panel_y2), (60, 60, 60), 1)

    # ── Posture status ───────────────────────────────────────────────────────
    status = analysis.get('overall', 'UNKNOWN')
    status_colour = {
        'GOOD':    ( 30, 210,  30),
        'BAD':     ( 30,  30, 240),
        'UNKNOWN': (160, 160, 160),
    }.get(status, (160, 160, 160))

    cv2.putText(frame, f"Posture : {status}", (12, 36),
                font, 0.88, status_colour, 2, cv2.LINE_AA)

    # ── Position ─────────────────────────────────────────────────────────────
    pos_label = analysis.get('posture_state', 'unknown').capitalize()
    cv2.putText(frame, f"Position: {pos_label}", (12, 66),
                font, 0.62, (210, 200,  50), 1, cv2.LINE_AA)

    # ── Angles ───────────────────────────────────────────────────────────────
    def _angle_row(label: str, value, is_bad: bool, y: int):
        colour = (40, 40, 220) if is_bad else (190, 190, 190)
        text   = f"{label}: {value:.1f}" + "\xb0" if value is not None else f"{label}: ---"
        cv2.putText(frame, text, (12, y), font, 0.60, colour, 1, cv2.LINE_AA)

    _angle_row("Neck    ", analysis.get('neck'),     analysis.get('neck_bad'),     y=96)
    _angle_row("Shoulder", analysis.get('shoulder'), analysis.get('shoulder_bad'), y=122)
    _angle_row("Torso   ", analysis.get('torso'),    analysis.get('torso_bad'),    y=148)

    # ── Session timer ─────────────────────────────────────────────────────────
    dur     = int(tracker.get_session_duration())
    timer   = f"{dur // 60:02d}:{dur % 60:02d}"
    cv2.putText(frame, f"Session : {timer}", (12, 178),
                font, 0.60, (150, 210, 255), 1, cv2.LINE_AA)

    # ── Posture score ─────────────────────────────────────────────────────────
    score = tracker.get_posture_score()
    if score is not None:
        s_text  = f"Score   : {score:.0f}%"
        s_colour = (30, 200, 30) if score >= 70 else (30, 30, 210)
    else:
        s_text  = "Score   : ---"
        s_colour = (130, 130, 130)
    cv2.putText(frame, s_text, (12, 208), font, 0.60, s_colour, 1, cv2.LINE_AA)

    # ── Quit hint (bottom-left) ───────────────────────────────────────────────
    cv2.putText(frame, "Press Q to quit", (10, h - 10),
                font, 0.48, (100, 100, 100), 1, cv2.LINE_AA)

    return frame


# ── Main loop ──────────────────────────────────────────────────────────────────

def main():
    print("=" * 54)
    print("   Real-Time Posture Analyzer")
    print("   YOLOv8n-Pose + OpenCV  |  press Q to quit")
    print("=" * 54)

    # ── GPU detection ─────────────────────────────────────────────────────────
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            print(f"[Init] GPU detected: {gpu_name}")
        else:
            print("[Init] No CUDA GPU found — running on CPU.")
    except ImportError:
        device = "cpu"
        print("[Init] torch not found — defaulting to CPU.")

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"[Init] Loading {MODEL_PATH}  (downloads ~6 MB on first run) ...")
    model = YOLO(MODEL_PATH)
    print("[Init] Model ready.")

    # ── Open webcam ───────────────────────────────────────────────────────────
    print(f"[Init] Opening camera {CAMERA_INDEX} ...")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)  # CAP_DSHOW for faster init on Windows
    if not cap.isOpened():
        # Fallback without backend flag
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[Error] Cannot open camera {CAMERA_INDEX}.  "
              "Change CAMERA_INDEX at the top of main.py.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # minimise latency
    print("[Init] Camera opened.")

    # ── Module setup ──────────────────────────────────────────────────────────
    analyzer = PostureAnalyzer()
    tracker  = SessionTracker()
    alerts   = AlertSystem()

    # ── Calibration ───────────────────────────────────────────────────────────
    ok = run_calibration(cap, model, analyzer, device)
    if not ok:
        cap.release()
        cv2.destroyAllWindows()
        alerts.cleanup()
        sys.exit(0)

    print("[Main] Monitoring started — press Q to quit and see your summary.\n")

    # ── Main capture loop ─────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Warning] Dropped frame — retrying ...")
            continue

        frame = cv2.flip(frame, 1)   # mirror so left/right matches user's perspective

        # ── YOLOv8 inference ──────────────────────────────────────────────────
        results = model(frame, verbose=False, conf=DETECTION_CONF, device=device)
        kps     = _best_person_keypoints(results)

        # ── Posture analysis ──────────────────────────────────────────────────
        if kps is not None:
            analysis = analyzer.analyze(kps)
        else:
            # No person detected this frame
            analysis = {
                'neck': None, 'shoulder': None, 'torso': None,
                'posture_state': 'unknown',
                'neck_bad': False, 'shoulder_bad': False, 'torso_bad': False,
                'overall': 'UNKNOWN',
            }

        # ── Session + alert update ────────────────────────────────────────────
        tracker.update(analysis['overall'], analysis['posture_state'])
        alerts.update(tracker.continuous_bad_duration)

        # ── Compose display frame ─────────────────────────────────────────────
        has_person = (results[0].keypoints is not None
                      and len(results[0].keypoints.data) > 0)

        # Draw YOLOv8 skeleton (suppress boxes/labels; keep keypoints + limbs)
        display = results[0].plot(conf=False, labels=False, boxes=False) \
                  if has_person else frame.copy()

        # Overlay HUD + alert
        display = _draw_hud(display, analysis, tracker)
        display = alerts.draw_alert(display)

        cv2.imshow(WINDOW_TITLE, display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ── Teardown ──────────────────────────────────────────────────────────────
    print("[Main] Shutting down ...")
    cap.release()
    cv2.destroyAllWindows()
    alerts.cleanup()

    # Print session summary to terminal
    tracker.print_summary()


if __name__ == "__main__":
    main()
