"""
models/yolov8_model.py
----------------------
YOLOv8n-Pose backend for the posture analyzer.

Uses the Ultralytics library to run YOLOv8n-pose inference.
CUDA is used automatically when a compatible GPU is available (e.g. RTX 5070).

COCO-17 keypoint indices used
-------------------------------
  0  nose          3  left_ear        4  right_ear
  5  left_shoulder 6  right_shoulder 11  left_hip
 12  right_hip    13  left_knee      14  right_knee

The model returns all 17 keypoints in pixel coordinates (x, y, conf).
We normalise x by frame width and y by frame height so the output matches
the contract defined in BaseModel.

Skeleton drawing
----------------
draw_skeleton() uses results[0].plot() which renders YOLOv8's own skeleton
(all 17 COCO joints and limbs) — richer than the 9-keypoint default.
"""

from __future__ import annotations

import numpy as np

from .base_model import BaseModel


# ── COCO-17 index → shared keypoint name mapping ─────────────────────────────
_COCO_TO_KEY: dict[int, str] = {
    0:  "nose",
    3:  "left_ear",
    4:  "right_ear",
    5:  "left_shoulder",
    6:  "right_shoulder",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
}


class YOLOv8Model(BaseModel):
    """
    YOLOv8n-Pose model wrapper.

    Parameters
    ----------
    model_path  : str
        Path to the .pt weights file.  Downloads automatically (~6 MB) if
        the file does not exist locally.
    conf        : float
        Person detection confidence threshold (0–1).
    """

    def __init__(self, model_path: str = "yolov8n-pose.pt", conf: float = 0.50):
        self._model_path  = model_path
        self._conf        = conf
        self._yolo        = None    # populated by load_model()
        self._device      = "cpu"   # overridden with "cuda" if available
        self._last_results = None   # stored after each predict() call for draw_skeleton()

    # ── BaseModel interface ───────────────────────────────────────────────────

    def get_model_name(self) -> str:
        """Return the display name used in the UI and session log."""
        return "YOLOv8n-Pose"

    def load_model(self) -> None:
        """
        Detect CUDA, then load YOLOv8n-pose weights.
        Prints device and model info to stdout.
        """
        # GPU detection
        try:
            import torch
            if torch.cuda.is_available():
                self._device = "cuda"
                print(f"[YOLOv8] GPU: {torch.cuda.get_device_name(0)}")
            else:
                print("[YOLOv8] No CUDA GPU — running on CPU.")
        except ImportError:
            print("[YOLOv8] torch not found — defaulting to CPU.")

        print(f"[YOLOv8] Loading {self._model_path} ...")
        from ultralytics import YOLO
        self._yolo = YOLO(self._model_path)
        print("[YOLOv8] Model ready.")

    def predict(self, frame: np.ndarray) -> dict | None:
        """
        Run YOLOv8n-pose inference and return normalized keypoints.

        Selects the person with the highest detection confidence when multiple
        people are visible.

        Returns None if no person is detected.
        """
        if self._yolo is None:
            raise RuntimeError("Call load_model() before predict().")

        h, w = frame.shape[:2]

        results = self._yolo(
            frame,
            verbose=False,
            conf=self._conf,
            device=self._device,
        )
        self._last_results = results  # cache for draw_skeleton()

        # ── Extract best-person keypoints ─────────────────────────────────
        r = results[0]
        if r.keypoints is None or len(r.keypoints.data) == 0:
            return None

        # Pick the detection with the highest bounding-box confidence
        if r.boxes is not None and len(r.boxes.conf) > 0:
            best_idx = int(r.boxes.conf.argmax())
        else:
            best_idx = 0

        # Shape: (17, 3) — columns are [x_pixel, y_pixel, confidence]
        kps_raw = r.keypoints.data[best_idx].cpu().numpy()

        # ── Build normalized keypoints dict ───────────────────────────────
        kps: dict = {}
        for idx, key in _COCO_TO_KEY.items():
            if idx < len(kps_raw):
                x_px, y_px, conf = float(kps_raw[idx, 0]), float(kps_raw[idx, 1]), float(kps_raw[idx, 2])
                # Normalise to [0, 1]
                kps[key] = (x_px / w, y_px / h, conf)
            else:
                kps[key] = (0.0, 0.0, 0.0)

        return kps

    def draw_skeleton(self, frame: np.ndarray,
                      keypoints: dict | None) -> np.ndarray:
        """
        Use YOLOv8's built-in renderer to draw all 17 COCO keypoints and
        limbs on the frame.  Falls back to the base-class 9-keypoint draw
        if no results are cached yet.
        """
        if self._last_results is None:
            return super().draw_skeleton(frame, keypoints)

        r = self._last_results[0]
        if r.keypoints is not None and len(r.keypoints.data) > 0:
            # plot() returns a BGR numpy array with skeleton drawn
            return r.plot(conf=False, labels=False, boxes=False)

        return frame.copy()
