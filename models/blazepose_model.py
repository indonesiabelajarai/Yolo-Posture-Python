"""
models/blazepose_model.py
-------------------------
BlazePose backend via MediaPipe Solutions.

Model details
-------------
  Library      : mediapipe >= 0.8
  Model        : mp.solutions.pose  (BlazePose)
  Complexity   : 1  (balanced speed vs. accuracy)
  Confidence   : min_detection_confidence=0.70, min_tracking_confidence=0.70
  Output       : 33 landmarks in normalized [0, 1] coordinates

MediaPipe landmark indices used
--------------------------------
  0   nose
  7   left_ear        8   right_ear
 11   left_shoulder  12   right_shoulder
 23   left_hip       24   right_hip
 25   left_knee      26   right_knee

The landmark visibility score is used as the confidence proxy.

Skeleton drawing
----------------
draw_skeleton() uses MediaPipe's own drawing utilities for rich visualization
of all 33 BlazePose landmarks and connections.
"""

from __future__ import annotations

import cv2
import numpy as np

from .base_model import BaseModel


# ── MediaPipe landmark index → shared keypoint name ──────────────────────────
_MP_TO_KEY: dict[int, str] = {
    0:  "nose",
    7:  "left_ear",
    8:  "right_ear",
    11: "left_shoulder",
    12: "right_shoulder",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
}


class BlazePoseModel(BaseModel):
    """
    MediaPipe BlazePose model wrapper.

    All 33 BlazePose landmarks are available for skeleton drawing, but only
    the 9 shared keypoints are returned by predict() to keep the downstream
    pipeline model-agnostic.
    """

    def __init__(self,
                 model_complexity: int   = 1,
                 min_det_conf:     float = 0.70,
                 min_track_conf:   float = 0.70):
        """
        Parameters
        ----------
        model_complexity : 0 (fastest) | 1 (balanced) | 2 (most accurate)
        min_det_conf     : minimum confidence for initial person detection
        min_track_conf   : minimum confidence for landmark tracking
        """
        self._complexity    = model_complexity
        self._min_det_conf  = min_det_conf
        self._min_track_conf = min_track_conf

        self._pose          = None   # mp.solutions.pose.Pose instance
        self._mp_pose       = None   # module reference (for drawing utils)
        self._mp_drawing    = None   # mp.solutions.drawing_utils
        self._mp_draw_styles = None  # mp.solutions.drawing_styles
        self._last_results  = None   # cached mp results for draw_skeleton()

    # ── BaseModel interface ───────────────────────────────────────────────────

    def get_model_name(self) -> str:
        return "BlazePose"

    def load_model(self) -> None:
        """
        Import MediaPipe and initialize the Pose solution.
        MediaPipe downloads model weights on the first call to process().
        """
        print("[BlazePose] Initialising MediaPipe Pose ...")
        import mediapipe as mp
        self._mp_pose       = mp.solutions.pose
        self._mp_drawing    = mp.solutions.drawing_utils
        self._mp_draw_styles = mp.solutions.drawing_styles

        self._pose = self._mp_pose.Pose(
            model_complexity         = self._complexity,
            min_detection_confidence = self._min_det_conf,
            min_tracking_confidence  = self._min_track_conf,
        )
        print("[BlazePose] Model ready.")

    def predict(self, frame: np.ndarray) -> dict | None:
        """
        Run BlazePose inference and return normalized keypoints.

        MediaPipe requires RGB input; we convert from OpenCV's BGR.
        Landmark coordinates are already normalized [0, 1].
        The landmark's visibility score is used as the confidence value.

        Returns None if no person is detected.
        """
        if self._pose is None:
            raise RuntimeError("Call load_model() before predict().")

        # Convert BGR → RGB (MediaPipe requirement)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # MediaPipe processes by reference; mark as not writeable for speed
        rgb.flags.writeable = False
        results = self._pose.process(rgb)
        rgb.flags.writeable = True

        self._last_results = results  # cache for draw_skeleton()

        if results.pose_landmarks is None:
            return None   # no person detected

        landmarks = results.pose_landmarks.landmark

        # ── Build normalized keypoints dict ───────────────────────────────
        # Visibility < 0.5 usually means the landmark is occluded / out of frame
        kps: dict = {}
        for idx, key in _MP_TO_KEY.items():
            lm   = landmarks[idx]
            conf = float(lm.visibility)    # visibility score used as confidence
            # Clamp coordinates to [0, 1] (MediaPipe can return slight out-of-bounds)
            x = max(0.0, min(1.0, float(lm.x)))
            y = max(0.0, min(1.0, float(lm.y)))
            kps[key] = (x, y, conf)

        return kps

    def draw_skeleton(self, frame: np.ndarray,
                      keypoints: dict | None) -> np.ndarray:
        """
        Draw all 33 BlazePose landmarks using MediaPipe's drawing utilities.
        Falls back to the base-class 9-keypoint draw if no results are cached.
        """
        if self._last_results is None or self._last_results.pose_landmarks is None:
            return super().draw_skeleton(frame, keypoints)

        out = frame.copy()

        # Draw all connections
        self._mp_drawing.draw_landmarks(
            out,
            self._last_results.pose_landmarks,
            self._mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self._mp_drawing.DrawingSpec(
                color=(0, 220, 0), thickness=2, circle_radius=4),
            connection_drawing_spec=self._mp_drawing.DrawingSpec(
                color=(0, 180, 0), thickness=2),
        )
        return out
