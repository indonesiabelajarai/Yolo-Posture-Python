"""
core/posture_analyzer.py
------------------------
Model-agnostic posture analysis engine.

This module ONLY works with the normalized keypoints dict produced by any
BaseModel subclass — it has NO knowledge of which model generated the data.

Three injury-risk angles are computed every frame:

  1. Neck inclination  — ear midpoint → shoulder midpoint vs. vertical
                         Ideal: 0°.  FHP risk increases past ~15°.
  2. Shoulder tilt     — angle of the shoulder line vs. horizontal
                         Ideal: 0°.  Asymmetric spinal loading past ~5°.
  3. Back lean         — shoulder midpoint → hip midpoint vs. vertical
                         Ideal: 0°.  Lumbar strain risk past ~10°.

All thresholds are RELATIVE to a personal calibration baseline captured at
startup, so they adapt to each user's natural resting posture:
  • Neck threshold  : baseline + 10°
  • Shoulder threshold: baseline + 8°
  • Back threshold  : baseline + 12°

Input keypoints format (normalized, from BaseModel.predict):
  {
    'nose':           (x, y, conf),   # 0-1 normalized, y increases downward
    'left_ear':       (x, y, conf),
    'right_ear':      (x, y, conf),
    'left_shoulder':  (x, y, conf),
    'right_shoulder': (x, y, conf),
    'left_hip':       (x, y, conf),
    'right_hip':      (x, y, conf),
    'left_knee':      (x, y, conf),
    'right_knee':     (x, y, conf),
  }
"""

from __future__ import annotations
import math


# ── Minimum per-keypoint confidence to use a detection ───────────────────────
_KP_CONF = 0.30

# ── Calibration tolerance added on top of the personal baseline ──────────────
_THRESHOLD_NECK     = 10.0   # degrees above baseline → bad neck
_THRESHOLD_SHOULDER =  8.0   # degrees above baseline → bad shoulder
_THRESHOLD_BACK     = 12.0   # degrees above baseline → bad back lean


# ── Low-level geometry helpers ────────────────────────────────────────────────

def _get(kps: dict, key: str) -> tuple[float, float] | None:
    """
    Return (x, y) for the requested keypoint if its confidence ≥ threshold.
    Returns None if the key is missing or confidence is too low.
    """
    pt = kps.get(key)
    if pt is None:
        return None
    x, y, c = pt
    return (x, y) if c >= _KP_CONF else None


def _mid(p1, p2):
    """
    Midpoint of two (x, y) tuples.
    Returns None if either point is None (one side not detected).
    """
    if p1 is None or p2 is None:
        return None
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)


def _angle_from_vertical(bottom, top) -> float | None:
    """
    Unsigned angle (degrees) between the vector bottom→top and the upward
    vertical axis (0, -1) in image coordinates (y increases downward).

    0°  = perfectly vertical (ideal spine / neck alignment)
    90° = completely horizontal

    Returns None if either point is None.
    """
    if bottom is None or top is None:
        return None
    dx = top[0] - bottom[0]
    # Flip y so that "up" is positive (image y increases downward)
    dy = bottom[1] - top[1]
    return math.degrees(math.atan2(abs(dx), max(abs(dy), 1e-6)))


def _angle_from_horizontal(p_left, p_right) -> float | None:
    """
    Unsigned angle (degrees) between the line p_left→p_right and horizontal.

    0°  = perfectly level (ideal shoulder alignment)
    90° = completely vertical

    Returns None if either point is None.
    """
    if p_left is None or p_right is None:
        return None
    dx = p_right[0] - p_left[0]
    dy = p_right[1] - p_left[1]
    return math.degrees(math.atan2(abs(dy), max(abs(dx), 1e-6)))


# ── Metric calculations ───────────────────────────────────────────────────────

def calculate_neck_angle(kps: dict) -> float | None:
    """
    Neck inclination: angle between ear-midpoint → shoulder-midpoint and the
    upward vertical.

    Interpretation
    --------------
    ~0°   : ears directly above shoulders (ideal cervical alignment)
    >15°  : head drifted forward (forward head posture / FHP)
            Every 2.5 cm forward adds ~4 kg of effective neck load.

    Falls back to whichever single ear is visible when one is occluded.
    """
    ear_mid = (_mid(_get(kps, "left_ear"),      _get(kps, "right_ear"))
               or _get(kps, "left_ear") or _get(kps, "right_ear"))
    sho_mid = (_mid(_get(kps, "left_shoulder"), _get(kps, "right_shoulder"))
               or _get(kps, "left_shoulder") or _get(kps, "right_shoulder"))
    return _angle_from_vertical(sho_mid, ear_mid)


def calculate_shoulder_angle(kps: dict) -> float | None:
    """
    Shoulder tilt: angle of the shoulder line relative to horizontal.

    Interpretation
    --------------
    ~0°  : shoulders level (ideal)
    >5°  : one shoulder measurably higher than the other
           Chronic imbalance causes asymmetric spinal loading.
    """
    l_sho = _get(kps, "left_shoulder")
    r_sho = _get(kps, "right_shoulder")
    return _angle_from_horizontal(l_sho, r_sho)


def calculate_back_angle(kps: dict) -> float | None:
    """
    Back lean: angle between shoulder-midpoint → hip-midpoint and the upward
    vertical (a proxy for torso uprightness).

    Interpretation
    --------------
    ~0°   : torso perfectly upright
    >10°  : leaning forward/backward — increased lumbar disc compression.
    """
    sho_mid = (_mid(_get(kps, "left_shoulder"), _get(kps, "right_shoulder"))
               or _get(kps, "left_shoulder") or _get(kps, "right_shoulder"))
    hip_mid = (_mid(_get(kps, "left_hip"),      _get(kps, "right_hip"))
               or _get(kps, "left_hip") or _get(kps, "right_hip"))
    return _angle_from_vertical(hip_mid, sho_mid)


# ── Sitting / Standing detection ──────────────────────────────────────────────

def detect_posture_state(kps: dict) -> str:
    """
    Classify the user's position as 'sitting', 'standing', or 'unknown'.

    Strategy
    --------
    Compare the vertical distance from hip-midpoint to knee-midpoint against a
    fraction of the torso length.  When sitting, the knees are roughly level
    with the hips; when standing they are well below.

    If hip keypoints are missing → 'unknown'.
    If knee keypoints are not visible → assume 'sitting' (typical desk setup).
    """
    hip_mid  = (_mid(_get(kps, "left_hip"),  _get(kps, "right_hip"))
                or _get(kps, "left_hip") or _get(kps, "right_hip"))
    knee_mid = (_mid(_get(kps, "left_knee"), _get(kps, "right_knee"))
                or _get(kps, "left_knee") or _get(kps, "right_knee"))

    if hip_mid is None:
        return "unknown"
    if knee_mid is None:
        # Knees not visible — most likely sitting at a desk
        return "sitting"

    sho_mid = (_mid(_get(kps, "left_shoulder"), _get(kps, "right_shoulder"))
               or _get(kps, "left_shoulder") or _get(kps, "right_shoulder"))

    # Use torso length as a scale-invariant reference
    torso_len = abs(hip_mid[1] - sho_mid[1]) if sho_mid else 0.25
    threshold = torso_len * 0.55

    # In image coords, y increases downward.
    # When standing, knees are far below hips → large positive difference.
    return "standing" if (knee_mid[1] - hip_mid[1]) > threshold else "sitting"


# ── PostureAnalyzer class ─────────────────────────────────────────────────────

class PostureAnalyzer:
    """
    Stateful analysis engine: compares live angles against a personal baseline.

    Workflow
    --------
    1. During calibration, call collect_calibration_sample(kps) for each frame.
    2. After collecting, call compute_baseline_from_samples(samples).
    3. Store the result via set_baseline(baseline).
    4. Call analyze(kps) every monitored frame to get the full analysis dict.
    """

    def __init__(self):
        self.baseline: dict | None = None

    # ── Calibration ───────────────────────────────────────────────────────────

    def collect_calibration_sample(self, kps: dict) -> dict | None:
        """
        Compute all three metrics from one calibration frame.

        Returns a sample dict, or None if the frame had insufficient keypoints
        to compute any metric (e.g. person not detected).
        """
        neck     = calculate_neck_angle(kps)
        shoulder = calculate_shoulder_angle(kps)
        back     = calculate_back_angle(kps)

        if all(v is None for v in (neck, shoulder, back)):
            return None

        return {"neck": neck, "shoulder": shoulder, "back": back}

    def compute_baseline_from_samples(self, samples: list) -> dict | None:
        """
        Average a list of calibration sample dicts into a single baseline.

        Each key is averaged over all samples that contain a non-None value
        for that key.  Returns None if the sample list is empty.
        """
        if not samples:
            return None

        baseline = {}
        for key in ("neck", "shoulder", "back"):
            vals = [s[key] for s in samples if s.get(key) is not None]
            if vals:
                baseline[key] = sum(vals) / len(vals)

        return baseline or None

    def set_baseline(self, baseline: dict) -> None:
        """Store the computed baseline and print it for the researcher."""
        self.baseline = baseline
        print("[PostureAnalyzer] Baseline angles set:")
        for k, v in baseline.items():
            print(f"  {k:10s}: {v:+.2f} deg")

    # ── Per-frame analysis ────────────────────────────────────────────────────

    def analyze(self, kps: dict) -> dict:
        """
        Full posture analysis for one frame.

        Parameters
        ----------
        kps : normalized keypoints dict from any BaseModel subclass

        Returns
        -------
        dict with keys:
          neck, shoulder, back     — raw metric angles (degrees) or None
          posture_state            — 'sitting' | 'standing' | 'unknown'
          neck_bad                 — True if neck deviates beyond threshold
          shoulder_bad             — True if shoulder tilt exceeds threshold
          back_bad                 — True if back lean exceeds threshold
          overall                  — 'GOOD' | 'BAD' | 'UNKNOWN'
        """
        neck     = calculate_neck_angle(kps)
        shoulder = calculate_shoulder_angle(kps)
        back     = calculate_back_angle(kps)
        state    = detect_posture_state(kps)

        result = dict(
            neck=neck,
            shoulder=shoulder,
            back=back,
            posture_state=state,
            neck_bad=False,
            shoulder_bad=False,
            back_bad=False,
            overall="UNKNOWN",
        )

        # Without a baseline, we cannot classify — return UNKNOWN
        if self.baseline is None:
            return result

        bad_count = 0
        checked   = 0

        # ── Neck inclination check ────────────────────────────────────────
        if neck is not None and "neck" in self.baseline:
            if (neck - self.baseline["neck"]) > _THRESHOLD_NECK:
                result["neck_bad"] = True
                bad_count += 1
            checked += 1

        # ── Shoulder tilt check ───────────────────────────────────────────
        if shoulder is not None and "shoulder" in self.baseline:
            if (shoulder - self.baseline["shoulder"]) > _THRESHOLD_SHOULDER:
                result["shoulder_bad"] = True
                bad_count += 1
            checked += 1

        # ── Back lean check ───────────────────────────────────────────────
        if back is not None and "back" in self.baseline:
            if (back - self.baseline["back"]) > _THRESHOLD_BACK:
                result["back_bad"] = True
                bad_count += 1
            checked += 1

        # ── Overall verdict ───────────────────────────────────────────────
        if checked == 0:
            result["overall"] = "UNKNOWN"
        elif bad_count == 0:
            result["overall"] = "GOOD"
        else:
            result["overall"] = "BAD"

        return result
