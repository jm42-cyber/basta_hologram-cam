"""
gestures.py
- Pinch detection (thumb tip <-> index tip), debounced across frames.
- Finger-stretch region: builds a polygon that elongates PAST each
  fingertip the more that finger is extended, so the effect visually
  "stretches" out along the fingers as you open/extend your hand,
  and pulls back tight to the palm when fingers curl.
"""

import math
import cv2
import numpy as np
from hand_tracking import WRIST, FINGER_TIPS, FINGER_MCPS, MIDDLE_MCP

PINCH_THRESHOLD_NORM = 0.35
PINCH_HOLD_FRAMES = 3

# How far (in units of hand-size) a fully-extended finger's trail
# stretches beyond the fingertip. Tune this to taste.
STRETCH_MULTIPLIER = 3.0
# Extension ratio (tip-to-mcp distance / hand size) below which a
# finger is considered "curled" and contributes no stretch. A relaxed
# resting hand sits around 0.6-0.7, so this needs to be well above
# that or it'll look "always stretched" even at rest.
CURL_FLOOR = 0.80


def _dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def get_hand_size(landmarks):
    """Wrist-to-middle-MCP distance, used to normalize everything else."""
    if WRIST not in landmarks or MIDDLE_MCP not in landmarks:
        return 1.0
    size = _dist(landmarks[WRIST], landmarks[MIDDLE_MCP])
    return max(size, 1.0)


def get_pinch_distance_normalized(landmarks):
    from hand_tracking import THUMB_TIP, INDEX_TIP
    if THUMB_TIP not in landmarks or INDEX_TIP not in landmarks:
        return 999
    hand_size = get_hand_size(landmarks)
    pinch_dist = _dist(landmarks[THUMB_TIP], landmarks[INDEX_TIP])
    return pinch_dist / hand_size


class PinchState:
    """Debounced pinch trigger: fires once per pinch, not every frame."""

    def __init__(self):
        self.hold_frames = 0
        self.fired = False

    def update(self, landmarks):
        normalized = get_pinch_distance_normalized(landmarks)
        is_pinching = normalized < PINCH_THRESHOLD_NORM

        if is_pinching:
            self.hold_frames += 1
        else:
            self.hold_frames = 0
            self.fired = False

        if self.hold_frames >= PINCH_HOLD_FRAMES and not self.fired:
            self.fired = True
            return True  # trigger this frame only
        return False


def build_stretch_polygon(landmarks):
    """
    Builds the effect-region polygon. Base points sit at the wrist and
    finger MCPs (the palm outline). Each fingertip contributes an extra
    point projected PAST the tip, along the mcp->tip direction, scaled
    by how extended that finger is. Curled fingers add no extra length,
    so the polygon hugs the palm; extended fingers make it balloon out
    into long points/trails.
    """
    if WRIST not in landmarks:
        return None

    hand_size = get_hand_size(landmarks)
    wrist = landmarks[WRIST]

    polygon = [(wrist[0], wrist[1])]

    for tip_idx, mcp_idx in zip(FINGER_TIPS, FINGER_MCPS):
        if tip_idx not in landmarks or mcp_idx not in landmarks:
            continue
        mcp = landmarks[mcp_idx]
        tip = landmarks[tip_idx]

        # base palm point (mcp) keeps the polygon anchored to the hand
        polygon.append((mcp[0], mcp[1]))

        dx, dy = tip[0] - mcp[0], tip[1] - mcp[1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-5:
            polygon.append((tip[0], tip[1]))
            continue

        extension_ratio = seg_len / hand_size
        stretch_amount = max(0.0, extension_ratio - CURL_FLOOR)
        extra_len = stretch_amount * STRETCH_MULTIPLIER * hand_size

        ux, uy = dx / seg_len, dy / seg_len
        stretched_x = int(tip[0] + ux * extra_len)
        stretched_y = int(tip[1] + uy * extra_len)

        polygon.append((tip[0], tip[1]))
        polygon.append((stretched_x, stretched_y))

    if len(polygon) < 3:
        return None
    hull = cv2.convexHull(np.array(polygon, dtype=np.int32))
    return [tuple(int(v) for v in pt[0]) for pt in hull]


def get_stretch_intensity(landmarks):
    """
    0.0 = fully curled fist, 1.0+ = fingers fully extended/spread.
    Useful for scaling effect opacity/particle count with how "open"
    the stretch gesture is.
    """
    hand_size = get_hand_size(landmarks)
    if WRIST not in landmarks:
        return 0.0

    ratios = []
    for tip_idx, mcp_idx in zip(FINGER_TIPS, FINGER_MCPS):
        if tip_idx in landmarks and mcp_idx in landmarks:
            seg_len = _dist(landmarks[tip_idx], landmarks[mcp_idx])
            ratios.append(seg_len / hand_size)

    if not ratios:
        return 0.0
    avg = sum(ratios) / len(ratios)
    return max(0.0, avg - CURL_FLOOR)


# --- Two-hand band: physics-driven rectangle ---------------------------
# Instead of a static/rigid quad, each of the 4 corners is a point-mass
# on a spring that chases the real fingertip landmark. That gives the
# band real inertia: it lags a beat behind fast hand motion, overshoots
# slightly, and settles - "flexible" because of physics, not because
# the shape itself is wavy. The shape is always a clean quad (rectangle-
# like), never a rippling ribbon.

BAND_STIFFNESS = 180.0   # higher = snappier, less lag
BAND_DAMPING = 16.0      # higher = less overshoot/wobble
BAND_MASS = 1.0
MAX_PHYSICS_DT = 1.0 / 20.0  # clamp so a dropped frame can't blow up the spring


class TwoHandBandPhysics:
    """
    Stateful spring-mass simulation for the 4 band corners (thumb-tip and
    index-tip of each hand). Call update() once per frame with the current
    landmarks; it returns the current (physically-settling) quad polygon.
    """

    def __init__(self, stiffness=BAND_STIFFNESS, damping=BAND_DAMPING, mass=BAND_MASS):
        self.stiffness = stiffness
        self.damping = damping
        self.mass = mass
        self.points = None  # key -> {"pos": np.array, "vel": np.array}

    def reset(self):
        """Drop physics state, e.g. when hands leave the frame - so the
        band snaps cleanly to the new position next time instead of
        springing in from a stale location."""
        self.points = None

    def _spring_step(self, state, target, dt):
        disp = state["pos"] - target
        accel = (-self.stiffness * disp - self.damping * state["vel"]) / self.mass
        state["vel"] = state["vel"] + accel * dt
        state["pos"] = state["pos"] + state["vel"] * dt
        return state["pos"]

    def update(self, landmarks_a, landmarks_b, dt=1.0 / 30.0):
        from hand_tracking import THUMB_TIP, INDEX_TIP

        if THUMB_TIP not in landmarks_a or INDEX_TIP not in landmarks_a:
            return None
        if THUMB_TIP not in landmarks_b or INDEX_TIP not in landmarks_b:
            return None

        targets = {
            "thumb_a": np.array(landmarks_a[THUMB_TIP][:2], dtype=np.float64),
            "index_a": np.array(landmarks_a[INDEX_TIP][:2], dtype=np.float64),
            "thumb_b": np.array(landmarks_b[THUMB_TIP][:2], dtype=np.float64),
            "index_b": np.array(landmarks_b[INDEX_TIP][:2], dtype=np.float64),
        }

        if self.points is None:
            # first frame (or just re-acquired both hands): snap in place,
            # no springing in from nowhere
            self.points = {k: {"pos": v.copy(), "vel": np.zeros(2)} for k, v in targets.items()}

        dt = min(max(dt, 1e-4), MAX_PHYSICS_DT)
        pts = {k: self._spring_step(self.points[k], v, dt) for k, v in targets.items()}

        polygon = [pts["thumb_a"], pts["thumb_b"], pts["index_b"], pts["index_a"]]
        return [(int(px), int(py)) for px, py in polygon]
