"""
posture_analyzer.py
-------------------
Core posture analysis logic.

Detects four injury-risk metrics visible from a front-facing webcam:

  1. Neck forward lean  — ear ahead of shoulder (forward head posture / FHP)
                          Predicts: cervical disc strain, tension headache
  2. Head tilt L/R      — one ear lower than the other
                          Predicts: cervicogenic pain, scalene tightness
  3. Shoulder tilt L/R  — one shoulder higher than the other
                          Predicts: uneven spinal loading, scoliosis stress
  4. Shoulder shrug     — shoulders raised toward ears (trapezius guarding)
                          Predicts: upper-trap tightness, thoracic kyphosis

All thresholds are relative to a personal calibration baseline captured at
startup, so the system adapts to each user's natural resting angles.
"""

import math
import numpy as np

# ── COCO-17 Keypoint Indices ───────────────────────────────────────────────
NOSE          = 0
LEFT_EYE      = 1;  RIGHT_EYE      = 2
LEFT_EAR      = 3;  RIGHT_EAR      = 4
LEFT_SHOULDER = 5;  RIGHT_SHOULDER = 6
LEFT_ELBOW    = 7;  RIGHT_ELBOW    = 8
LEFT_WRIST    = 9;  RIGHT_WRIST    = 10
LEFT_HIP      = 11; RIGHT_HIP      = 12
LEFT_KNEE     = 13; RIGHT_KNEE     = 14
LEFT_ANKLE    = 15; RIGHT_ANKLE    = 16

_KP_CONF = 0.30   # minimum per-keypoint confidence to trust a detection


# ── Low-level helpers ──────────────────────────────────────────────────────

def _get(kps: np.ndarray, idx: int):
    """Return (x, y) for keypoint *idx* if confidence ≥ threshold, else None."""
    if kps is None or idx >= len(kps):
        return None
    x, y, c = float(kps[idx, 0]), float(kps[idx, 1]), float(kps[idx, 2])
    return (x, y) if c >= _KP_CONF else None


def _mid(p1, p2):
    """Midpoint of two (x,y) tuples. Returns None if either missing."""
    if p1 is None or p2 is None:
        return None
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)


def _dist(p1, p2):
    """Euclidean distance between two (x,y) tuples."""
    if p1 is None or p2 is None:
        return None
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _angle_from_vertical(bottom, top):
    """
    Unsigned angle (degrees) between vector bottom→top and the upward vertical.
    0° = perfectly vertical, 90° = horizontal.
    Image coords: y increases downward, so upward direction = (0, -1).
    """
    if bottom is None or top is None:
        return None
    dx = top[0]  - bottom[0]
    dy = bottom[1] - top[1]        # flip so "up" is positive
    return math.degrees(math.atan2(abs(dx), max(abs(dy), 1e-6)))


# ── Metric 1 — Neck Forward Lean ──────────────────────────────────────────

def calculate_neck_angle(kps: np.ndarray):
    """
    Angle between the ear-midpoint → shoulder-midpoint vector and the vertical.

    Interpretation
    --------------
    ~0°  : ears directly above shoulders — ideal cervical alignment
    >15° : head has drifted forward of shoulders (FHP)
           Each 2.5 cm of forward head posture adds ~4 kg of effective neck load.
    """
    ear_mid = (_mid(_get(kps, LEFT_EAR),      _get(kps, RIGHT_EAR))
               or _get(kps, LEFT_EAR) or _get(kps, RIGHT_EAR))
    sho_mid = (_mid(_get(kps, LEFT_SHOULDER), _get(kps, RIGHT_SHOULDER))
               or _get(kps, LEFT_SHOULDER) or _get(kps, RIGHT_SHOULDER))
    return _angle_from_vertical(sho_mid, ear_mid)


# ── Metric 2 — Head Tilt Left / Right ─────────────────────────────────────

def calculate_head_tilt(kps: np.ndarray):
    """
    Signed angle of lateral head tilt.

    Uses ears; falls back to eyes if ears are occluded.

    Return value
    ------------
    Positive : head tilted RIGHT (right ear lower in image)
    Negative : head tilted LEFT  (left ear lower in image)
    ~0°      : head level

    Clinical relevance
    ------------------
    Persistent tilt >8° stresses the ipsilateral scalene and
    levator-scapulae muscles and can cause cervicogenic headache.
    """
    l = _get(kps, LEFT_EAR)  or _get(kps, LEFT_EYE)
    r = _get(kps, RIGHT_EAR) or _get(kps, RIGHT_EYE)

    if l is None or r is None:
        return None

    dx = r[0] - l[0]        # positive = right landmark is to the right (normal)
    dy = r[1] - l[1]        # positive = right landmark is LOWER → right tilt

    magnitude = math.degrees(math.atan2(abs(dy), max(abs(dx), 1e-6)))
    return magnitude if dy >= 0 else -magnitude


# ── Metric 3 — Shoulder Tilt Left / Right ─────────────────────────────────

def calculate_shoulder_tilt(kps: np.ndarray):
    """
    Signed angle of shoulder line relative to horizontal.

    Return value
    ------------
    Positive : left shoulder is HIGHER than right  (left shoulder lower y)
    Negative : right shoulder is HIGHER than left
    ~0°      : shoulders level

    Clinical relevance
    ------------------
    Chronic shoulder imbalance causes asymmetric spinal loading
    and can worsen existing scoliosis or create muscular imbalances.
    """
    l = _get(kps, LEFT_SHOULDER)
    r = _get(kps, RIGHT_SHOULDER)

    if l is None or r is None:
        return None

    dx = r[0] - l[0]   # should be positive
    dy = r[1] - l[1]   # positive = right shoulder LOWER → left shoulder higher

    magnitude = math.degrees(math.atan2(abs(dy), max(abs(dx), 1e-6)))
    # Positive = left high (right shoulder is lower, dy > 0)
    return magnitude if dy >= 0 else -magnitude


# ── Metric 4 — Shoulder Shrug ─────────────────────────────────────────────

def calculate_shoulder_shrug(kps: np.ndarray):
    """
    Normalized ear-to-shoulder vertical gap.

    Computed as: (shoulder_mid.y - ear_mid.y) / shoulder_width

    In image coordinates shoulder_mid.y > ear_mid.y (shoulders are below ears),
    so the result is normally POSITIVE and relatively constant.
    When the user shrugs, shoulders rise toward the ears → this ratio DECREASES.

    Clinical relevance
    ------------------
    Habitual shoulder shrugging activates the upper trapezius and can
    compress the cervical spine, mimicking or worsening kyphotic posture.
    A decrease of >0.12 from baseline is considered a significant shrug.
    """
    ear_mid = (_mid(_get(kps, LEFT_EAR),      _get(kps, RIGHT_EAR))
               or _get(kps, LEFT_EAR) or _get(kps, RIGHT_EAR))
    sho_mid = (_mid(_get(kps, LEFT_SHOULDER), _get(kps, RIGHT_SHOULDER))
               or _get(kps, LEFT_SHOULDER) or _get(kps, RIGHT_SHOULDER))
    l_sho   = _get(kps, LEFT_SHOULDER)
    r_sho   = _get(kps, RIGHT_SHOULDER)

    if ear_mid is None or sho_mid is None:
        return None

    vertical_gap = sho_mid[1] - ear_mid[1]   # positive = shoulders below ears

    # Normalise by shoulder width to make the ratio camera-distance independent
    if l_sho and r_sho:
        width = abs(r_sho[0] - l_sho[0])
        if width > 20:
            return vertical_gap / width

    return None   # cannot normalise without both shoulders


# ── Sitting / Standing Detection ──────────────────────────────────────────

def detect_posture_state(kps: np.ndarray) -> str:
    """
    Classify as 'sitting', 'standing', or 'unknown' from hip/knee geometry.
    If knees are not visible, defaults to 'sitting' (typical desk scenario).
    """
    hip_mid  = (_mid(_get(kps, LEFT_HIP),  _get(kps, RIGHT_HIP))
                or _get(kps, LEFT_HIP) or _get(kps, RIGHT_HIP))
    knee_mid = (_mid(_get(kps, LEFT_KNEE), _get(kps, RIGHT_KNEE))
                or _get(kps, LEFT_KNEE) or _get(kps, RIGHT_KNEE))

    if hip_mid is None:
        return 'unknown'
    if knee_mid is None:
        return 'sitting'

    sho_mid = (_mid(_get(kps, LEFT_SHOULDER), _get(kps, RIGHT_SHOULDER))
               or _get(kps, LEFT_SHOULDER) or _get(kps, RIGHT_SHOULDER))

    torso_len = abs(hip_mid[1] - sho_mid[1]) if sho_mid else 80
    threshold = torso_len * 0.55

    return 'standing' if (knee_mid[1] - hip_mid[1]) > threshold else 'sitting'


# ── PostureAnalyzer Class ─────────────────────────────────────────────────

class PostureAnalyzer:
    """
    Stateful analysis engine that compares live angles against a
    personal calibration baseline.

    Workflow
    --------
    1. Collect calibration samples via collect_calibration_sample()
    2. Average them via compute_baseline_from_samples()
    3. Store via set_baseline()
    4. Call analyze() every frame
    """

    # Degrees / ratio above baseline before flagging as bad
    _DEFAULT_THRESHOLDS = {
        'neck':     15.0,    # degrees — forward head posture
        'head_tilt': 8.0,    # degrees — lateral head tilt
        'shoulder': 10.0,    # degrees — shoulder height imbalance
        'shrug':     0.12,   # ratio  — shoulder elevation toward ears
    }

    def __init__(self):
        self.baseline   = None
        self.thresholds = dict(self._DEFAULT_THRESHOLDS)

    # ── Calibration ──────────────────────────────────────────────────────

    def collect_calibration_sample(self, kps: np.ndarray):
        """
        Compute all four metrics from one frame.
        Returns a sample dict, or None if no metrics could be computed.
        """
        neck     = calculate_neck_angle(kps)
        tilt     = calculate_head_tilt(kps)
        shoulder = calculate_shoulder_tilt(kps)
        shrug    = calculate_shoulder_shrug(kps)

        if all(v is None for v in (neck, tilt, shoulder, shrug)):
            return None

        return {
            'neck':     neck,
            'head_tilt': tilt,
            'shoulder': shoulder,
            'shrug':    shrug,
        }

    def compute_baseline_from_samples(self, samples: list):
        """Average a list of calibration sample dicts into one baseline."""
        if not samples:
            return None
        baseline = {}
        for key in ('neck', 'head_tilt', 'shoulder', 'shrug'):
            vals = [s[key] for s in samples if s.get(key) is not None]
            if vals:
                baseline[key] = sum(vals) / len(vals)
        return baseline or None

    def set_baseline(self, baseline: dict):
        self.baseline = baseline
        print("[PostureAnalyzer] Baseline set:")
        for k, v in baseline.items():
            unit = " (ratio)" if k == 'shrug' else "°"
            print(f"  {k:12s}: {v:+.3f}{unit}")

    # ── Per-frame analysis ────────────────────────────────────────────────

    def analyze(self, kps: np.ndarray) -> dict:
        """
        Full posture analysis for one frame.

        Returns
        -------
        dict with keys:
          neck, head_tilt, shoulder, shrug            — raw metric values
          posture_state                               — sitting/standing/unknown
          neck_bad, head_tilt_bad, shoulder_bad,
          shrug_bad                                   — per-metric flags
          shoulder_direction                          — 'left_high'|'right_high'|'level'
          head_tilt_direction                         — 'left'|'right'|'level'
          overall                                     — 'GOOD'|'BAD'|'UNKNOWN'
          warnings                                    — list of plain-English warnings
        """
        neck     = calculate_neck_angle(kps)
        tilt     = calculate_head_tilt(kps)
        shoulder = calculate_shoulder_tilt(kps)
        shrug    = calculate_shoulder_shrug(kps)
        state    = detect_posture_state(kps)

        result = dict(
            neck=neck,
            head_tilt=tilt,
            shoulder=shoulder,
            shrug=shrug,
            posture_state=state,
            neck_bad=False,
            head_tilt_bad=False,
            shoulder_bad=False,
            shrug_bad=False,
            shoulder_direction=None,
            head_tilt_direction=None,
            overall='UNKNOWN',
            warnings=[],
        )

        if self.baseline is None:
            return result

        bad_count = 0
        checked   = 0
        warnings  = []

        # ── Neck forward lean ────────────────────────────────────────────
        if neck is not None and 'neck' in self.baseline:
            deviation = neck - self.baseline['neck']   # signed: positive = worse
            if deviation > self.thresholds['neck']:
                result['neck_bad'] = True
                bad_count += 1
                warnings.append("Forward head posture (neck strain risk)")
            checked += 1

        # ── Head tilt ────────────────────────────────────────────────────
        if tilt is not None and 'head_tilt' in self.baseline:
            deviation = abs(tilt - self.baseline['head_tilt'])
            result['head_tilt_direction'] = (
                'right' if tilt >  0.5 else
                'left'  if tilt < -0.5 else 'level'
            )
            if deviation > self.thresholds['head_tilt']:
                result['head_tilt_bad'] = True
                bad_count += 1
                dir_word = result['head_tilt_direction'].capitalize()
                warnings.append(f"Head tilted {dir_word} (cervical strain risk)")
            checked += 1

        # ── Shoulder tilt ────────────────────────────────────────────────
        if shoulder is not None and 'shoulder' in self.baseline:
            deviation = abs(shoulder - self.baseline['shoulder'])
            result['shoulder_direction'] = (
                'left_high'  if shoulder >  0.5 else
                'right_high' if shoulder < -0.5 else 'level'
            )
            if deviation > self.thresholds['shoulder']:
                result['shoulder_bad'] = True
                bad_count += 1
                dir_label = {
                    'left_high':  "Left shoulder raised",
                    'right_high': "Right shoulder raised",
                    'level':      "Uneven shoulder height",
                }.get(result['shoulder_direction'], "Uneven shoulders")
                warnings.append(f"{dir_label} (asymmetric spinal load)")
            checked += 1

        # ── Shoulder shrug ────────────────────────────────────────────────
        if shrug is not None and 'shrug' in self.baseline:
            # Shrug = ratio dropped below baseline (shoulders rose toward ears)
            deviation = self.baseline['shrug'] - shrug   # positive = shrugging
            if deviation > self.thresholds['shrug']:
                result['shrug_bad'] = True
                bad_count += 1
                warnings.append("Shoulders shrugged (trapezius / kyphosis risk)")
            checked += 1

        # ── Overall verdict ──────────────────────────────────────────────
        if checked == 0:
            result['overall'] = 'UNKNOWN'
        elif bad_count == 0:
            result['overall'] = 'GOOD'
        else:
            result['overall'] = 'BAD'

        result['warnings'] = warnings
        return result
