"""
models/base_model.py
--------------------
Abstract base class that every pose-estimation model must subclass.

Contract
--------
  load_model()   — load weights from disk / download on first run
  predict(frame) — run inference; return normalized keypoints dict OR None
  get_model_name()— return a short human-readable string (shown in the UI)

Keypoints dict format
---------------------
Every model returns the SAME nine keys so the rest of the pipeline is
model-agnostic.  Values are (x, y, confidence) tuples where:
  • x, y  are NORMALIZED to [0, 1]  (0,0 = top-left, 1,1 = bottom-right)
  • confidence is in [0, 1]

  {
    'nose':           (x, y, conf),
    'left_ear':       (x, y, conf),
    'right_ear':      (x, y, conf),
    'left_shoulder':  (x, y, conf),
    'right_shoulder': (x, y, conf),
    'left_hip':       (x, y, conf),
    'right_hip':      (x, y, conf),
    'left_knee':      (x, y, conf),
    'right_knee':     (x, y, conf),
  }

Missing or low-confidence keypoints should still appear in the dict with
confidence = 0.0 rather than being omitted, so callers can always do
kps['nose'] without a KeyError.

Skeleton drawing
----------------
The default draw_skeleton() implementation draws circles + lines using the
nine returned keypoints.  Model subclasses may override it for richer output
(e.g. YOLOv8 can use its built-in results.plot(); BlazePose can use
mediapipe's drawing utilities).
"""

from __future__ import annotations
from abc import ABC, abstractmethod

import cv2
import numpy as np


# ── Skeleton limb connections (using the 9 shared keypoint names) ────────────
SKELETON_CONNECTIONS: list[tuple[str, str]] = [
    ("nose",           "left_ear"),
    ("nose",           "right_ear"),
    ("left_ear",       "left_shoulder"),
    ("right_ear",      "right_shoulder"),
    ("left_shoulder",  "right_shoulder"),
    ("left_shoulder",  "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip",       "right_hip"),
    ("left_hip",       "left_knee"),
    ("right_hip",      "right_knee"),
]

# Minimum per-keypoint confidence to render a point / segment
_DRAW_CONF = 0.30


class BaseModel(ABC):
    """
    Abstract base class for all pose-estimation backends.

    Subclasses must implement load_model(), predict(), and get_model_name().
    draw_skeleton() has a default OpenCV implementation that any model can
    override for better visualization.
    """

    # ── Required overrides ────────────────────────────────────────────────────

    @abstractmethod
    def load_model(self) -> None:
        """
        Load model weights into memory.

        Called once at startup.  May download weights on first run.
        Should print progress to stdout so the user knows what is happening.
        """

    @abstractmethod
    def predict(self, frame: np.ndarray) -> dict | None:
        """
        Run inference on a single BGR frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image from OpenCV, shape (H, W, 3).

        Returns
        -------
        dict  — nine-key normalized keypoints dict (see module docstring)
        None  — if no person is detected in the frame
        """

    @abstractmethod
    def get_model_name(self) -> str:
        """Return a short human-readable model name, e.g. 'YOLOv8n-Pose'."""

    # ── Default skeleton drawing ──────────────────────────────────────────────

    def draw_skeleton(self, frame: np.ndarray,
                      keypoints: dict | None) -> np.ndarray:
        """
        Draw the nine-keypoint skeleton on a copy of *frame* using OpenCV.

        Limbs are drawn as green lines; keypoints as red circles with a
        white outline.  Low-confidence points (< _DRAW_CONF) are skipped.

        Subclasses may override this to use richer annotations (e.g. all 17
        COCO keypoints instead of just the 9 shared ones).

        Returns the annotated frame (does NOT modify the input in-place).
        """
        out = frame.copy()
        if keypoints is None:
            return out

        h, w = frame.shape[:2]

        def to_px(pt):
            """Convert normalized (x, y) to integer pixel coordinates."""
            return int(pt[0] * w), int(pt[1] * h)

        # ── Draw limb lines ────────────────────────────────────────────────
        for key_a, key_b in SKELETON_CONNECTIONS:
            pt_a = keypoints.get(key_a)
            pt_b = keypoints.get(key_b)
            if (pt_a is not None and pt_b is not None
                    and pt_a[2] >= _DRAW_CONF and pt_b[2] >= _DRAW_CONF):
                cv2.line(out, to_px(pt_a), to_px(pt_b),
                         (0, 230, 0), 2, cv2.LINE_AA)

        # ── Draw keypoint circles ──────────────────────────────────────────
        for pt in keypoints.values():
            if pt is not None and pt[2] >= _DRAW_CONF:
                cx, cy = to_px(pt)
                cv2.circle(out, (cx, cy), 5, (0, 0, 220), -1, cv2.LINE_AA)
                cv2.circle(out, (cx, cy), 5, (255, 255, 255), 1, cv2.LINE_AA)

        return out
