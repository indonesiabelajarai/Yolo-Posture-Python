"""
models/movenet_model.py
-----------------------
MoveNet Lightning backend (TensorFlow Lite).

Model details
-------------
  Architecture : MoveNet SinglePose Lightning
  Input        : (1, 192, 192, 3)  float32, pixel values in [0, 255]
  Output       : (1, 1, 17, 3)     float32
                 — 17 COCO keypoints in [y_norm, x_norm, confidence] order
                   all values normalized to [0, 1]

Auto-download
-------------
  If models/movenet_lightning.tflite is not present, the file is downloaded
  automatically from TensorFlow Hub on the first run.

COCO-17 keypoint indices (same ordering as YOLOv8)
---------------------------------------------------
  0  nose         1  left_eye      2  right_eye
  3  left_ear     4  right_ear     5  left_shoulder
  6  right_shoulder 7 left_elbow  8  right_elbow
  9  left_wrist  10  right_wrist 11  left_hip
 12  right_hip   13  left_knee   14  right_knee
 15  left_ankle  16  right_ankle

Note: MoveNet output is [y, x, conf] (row-major), not [x, y, conf].
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .base_model import BaseModel


# ── TFLite interpreter resolver ───────────────────────────────────────────────
# TensorFlow does not yet publish wheels for Python 3.13/3.14.
# Try the lighter-weight alternatives first, then fall back to full TF.

def _get_tflite_interpreter():
    """
    Return a TFLite Interpreter class, trying packages in order of preference:

    1. ai-edge-litert  — Google's modern lightweight TFLite runtime
                         (install: pip install ai-edge-litert)
    2. tflite-runtime  — older standalone runtime (Python 3.9–3.11)
                         (install: pip install tflite-runtime)
    3. tensorflow      — full TF; works on Python 3.9–3.12
                         (install: pip install tensorflow OR tensorflow-cpu)

    Raises RuntimeError with a helpful install message if none are found.
    """
    try:
        from ai_edge_litert.interpreter import Interpreter
        print("[MoveNet] Using ai-edge-litert interpreter.")
        return Interpreter
    except ImportError:
        pass

    try:
        import tflite_runtime.interpreter as _tfl
        print("[MoveNet] Using tflite-runtime interpreter.")
        return _tfl.Interpreter
    except ImportError:
        pass

    try:
        import tensorflow as tf
        print("[MoveNet] Using tensorflow.lite interpreter.")
        return tf.lite.Interpreter
    except ImportError:
        pass

    raise RuntimeError(
        "No TFLite interpreter found.  Install one of:\n"
        "  pip install ai-edge-litert     (Python 3.9-3.13, recommended)\n"
        "  pip install tflite-runtime     (Python 3.9-3.11)\n"
        "  pip install tensorflow-cpu     (Python 3.9-3.12, heavier)\n"
        "\nIf your Python is 3.14+, create a Python 3.12 venv:\n"
        "  py -3.12 -m venv venv312 && venv312\\Scripts\\pip install ai-edge-litert"
    )


# ── Model file location ───────────────────────────────────────────────────────
_MODEL_DIR  = Path(__file__).resolve().parent
_MODEL_FILE = _MODEL_DIR / "movenet_lightning.tflite"

# ── Download URLs (tried in order) ───────────────────────────────────────────
# Primary: official Google storage bucket
# Fallback: TensorFlow Hub with lite-format query param
_DOWNLOAD_URLS = [
    "https://storage.googleapis.com/download.tensorflow.org/models/tflite/posenet_mobilenet_v1_100_257x257_multi_kpt_stripped.tflite",
    "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/float16/4?lite-format=tflite",
]
# Correct primary URL for MoveNet Lightning float16 v4:
_DOWNLOAD_URLS = [
    "https://storage.googleapis.com/movenet/MoveNet.SinglePose.Lightning.tflite",
    "https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/float16/4?lite-format=tflite",
]

# ── COCO index → shared keypoint name ────────────────────────────────────────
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

# ── Input dimensions ──────────────────────────────────────────────────────────
_INPUT_SIZE = 192   # model expects 192 × 192


class MoveNetModel(BaseModel):
    """
    MoveNet Lightning (TFLite) model wrapper.

    Uses TensorFlow Lite interpreter directly — does NOT require the full
    TensorFlow training framework at runtime, only `tensorflow` package for
    the Lite interpreter.
    """

    def __init__(self):
        self._interpreter = None  # tf.lite.Interpreter, set in load_model()
        self._input_idx   = None  # tensor index for the input
        self._output_idx  = None  # tensor index for the output
        self._last_full_kps: np.ndarray | None = None   # (17, 3) last raw output
        self._last_frame_shape: tuple = (480, 640)       # (H, W) for draw_skeleton

    # ── BaseModel interface ───────────────────────────────────────────────────

    def get_model_name(self) -> str:
        return "MoveNet Lightning"

    def load_model(self) -> None:
        """
        Download the TFLite model if needed, then load it into the interpreter.
        """
        self._ensure_model_file()

        print("[MoveNet] Loading TFLite model ...")
        Interpreter = _get_tflite_interpreter()
        self._interpreter = Interpreter(model_path=str(_MODEL_FILE))
        self._interpreter.allocate_tensors()

        input_details  = self._interpreter.get_input_details()
        output_details = self._interpreter.get_output_details()
        self._input_idx  = input_details[0]["index"]
        self._output_idx = output_details[0]["index"]

        print(f"[MoveNet] Model ready.  Input: {input_details[0]['shape']}")

    def predict(self, frame: np.ndarray) -> dict | None:
        """
        Pre-process the frame, run MoveNet inference, return normalized kps.

        Steps:
          1. Resize frame to 192×192
          2. Convert to float32 (values in [0, 255])
          3. Run interpreter
          4. Parse output: shape (1, 1, 17, 3) with [y, x, conf] per keypoint
          5. Return nine-key dict with (x, y, conf) normalized to [0, 1]
        """
        if self._interpreter is None:
            raise RuntimeError("Call load_model() before predict().")

        self._last_frame_shape = frame.shape[:2]  # (H, W)

        # ── Pre-processing ────────────────────────────────────────────────
        img = cv2.resize(frame, (_INPUT_SIZE, _INPUT_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = np.expand_dims(img.astype(np.float32), axis=0)  # (1,192,192,3)

        # ── Inference ─────────────────────────────────────────────────────
        self._interpreter.set_tensor(self._input_idx, img_tensor)
        self._interpreter.invoke()

        # Output shape: (1, 1, 17, 3) — values are [y_norm, x_norm, confidence]
        raw = self._interpreter.get_tensor(self._output_idx)
        kps_raw = raw[0, 0]   # shape: (17, 3)

        # Check if the model detected anything useful (min confidence gate)
        max_conf = float(kps_raw[:, 2].max())
        if max_conf < 0.10:
            return None   # no person detected

        self._last_full_kps = kps_raw.copy()

        # ── Build normalized keypoints dict ───────────────────────────────
        # MoveNet outputs [y, x, conf]; we reorder to (x, y, conf)
        kps: dict = {}
        for idx, key in _COCO_TO_KEY.items():
            y_n, x_n, conf = float(kps_raw[idx, 0]), float(kps_raw[idx, 1]), float(kps_raw[idx, 2])
            kps[key] = (x_n, y_n, conf)

        return kps

    def draw_skeleton(self, frame: np.ndarray,
                      keypoints: dict | None) -> np.ndarray:
        """
        Draw all 17 COCO keypoints (not just the 9 shared ones) using the
        full raw output stored from the last predict() call.
        Falls back to the base-class 9-keypoint draw if no data is cached.
        """
        if self._last_full_kps is None or keypoints is None:
            return super().draw_skeleton(frame, keypoints)

        out = frame.copy()
        h, w = frame.shape[:2]

        kps_raw = self._last_full_kps   # shape (17, 3), values [y, x, conf]

        # ── COCO skeleton connections (index pairs) ───────────────────────
        connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),           # head
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # arms
            (5, 11), (6, 12), (11, 12),                # torso
            (11, 13), (13, 15), (12, 14), (14, 16),   # legs
        ]

        for i, j in connections:
            y1, x1, c1 = kps_raw[i]
            y2, x2, c2 = kps_raw[j]
            if c1 >= 0.30 and c2 >= 0.30:
                p1 = (int(x1 * w), int(y1 * h))
                p2 = (int(x2 * w), int(y2 * h))
                cv2.line(out, p1, p2, (0, 230, 0), 2, cv2.LINE_AA)

        for y_n, x_n, conf in kps_raw:
            if conf >= 0.30:
                cx, cy = int(x_n * w), int(y_n * h)
                cv2.circle(out, (cx, cy), 5, (0, 0, 220), -1, cv2.LINE_AA)
                cv2.circle(out, (cx, cy), 5, (255, 255, 255), 1, cv2.LINE_AA)

        return out

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _ensure_model_file() -> None:
        """
        Download the TFLite model if it is not already present locally.
        Tries each URL in _DOWNLOAD_URLS in order.
        Raises RuntimeError if all downloads fail.
        """
        if _MODEL_FILE.exists():
            print(f"[MoveNet] Model file found: {_MODEL_FILE}")
            return

        print(f"[MoveNet] Model not found — downloading to {_MODEL_FILE} ...")
        _MODEL_DIR.mkdir(parents=True, exist_ok=True)

        last_err = None
        for url in _DOWNLOAD_URLS:
            try:
                print(f"[MoveNet]   Trying: {url}")
                urllib.request.urlretrieve(url, str(_MODEL_FILE))
                print("[MoveNet] Download complete.")
                return
            except Exception as exc:
                last_err = exc
                print(f"[MoveNet]   Failed ({exc})")

        raise RuntimeError(
            f"Could not download MoveNet Lightning TFLite model.\n"
            f"Last error: {last_err}\n\n"
            "Please download it manually:\n"
            "  URL: https://tfhub.dev/google/lite-model/movenet/singlepose/lightning/tflite/float16/4\n"
            f"  Save as: {_MODEL_FILE}"
        )
