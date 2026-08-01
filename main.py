"""
main.py
Hologram Glitch Band - real-time webcam hand-effect system.

Controls:
  c = switch camera
  n = next effect (manual)
  p = previous effect (manual)
  q = quit

Pinch (thumb + index) also cycles to the next effect automatically.
"""

import cv2

import numpy as np

from hand_tracking import HandTracker, draw_skeleton
from gestures import (
    PinchState,
    build_stretch_polygon,
    get_stretch_intensity,
    TwoHandBandPhysics,
)
from effects import EFFECTS, apply_effect

REQUESTED_WIDTH = 1280
REQUESTED_HEIGHT = 720

SHOW_DEBUG_POLYGON = True  # press 'd' to toggle - draws the stretch outline


def scan_cameras(max_index=4):
    available = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                available.append(i)
        cap.release()
    return available


def open_camera(index):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUESTED_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUESTED_HEIGHT)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, actual_w, actual_h


ACCENT = (255, 190, 80)     # BGR - warm cyan-orange, matches the effect palette
INK = (235, 235, 235)       # near-white text
DIM = (150, 150, 150)       # secondary text
PANEL_BG = (30, 26, 22)     # dark translucent panel


def _rounded_rect(img, top_left, bottom_right, color, radius=10):
    """Filled rounded-rect, drawn onto `img` (used pre-blend on an overlay)."""
    x1, y1 = top_left
    x2, y2 = bottom_right
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1, cv2.LINE_AA)
    for cx, cy in [(x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                   (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)]:
        cv2.circle(img, (cx, cy), radius, color, -1, cv2.LINE_AA)


def draw_ui(frame, effect_name, effect_index, cam_index, res, fps):
    """Minimal, modern HUD: a translucent pill up top with the current
    effect + a carousel of dots, and a slim translucent bar along the
    bottom with status/controls. No clutter, no hard-edged text-on-video."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # --- top pill: effect name + progress dots -----------------------
    label = effect_name.replace("_", " ").title()
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    n_effects = len(EFFECTS)
    dots_w = n_effects * 14
    pill_w = max(text_w + 70, dots_w + 40)
    pill_h = 56
    px, py = 20, 20
    _rounded_rect(overlay, (px, py), (px + pill_w, py + pill_h), PANEL_BG, radius=pill_h // 2)

    # accent dot + effect name
    cv2.circle(overlay, (px + 26, py + pill_h // 2), 5, ACCENT, -1, cv2.LINE_AA)
    cv2.putText(overlay, label, (px + 42, py + pill_h // 2 + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, INK, 2, cv2.LINE_AA)

    # carousel dots (which of N effects is active) along the pill's bottom edge
    dots_start_x = px + pill_w - dots_w - 4
    dot_y = py + pill_h - 12
    for i in range(n_effects):
        cx = dots_start_x + i * 14 + 4
        if i == effect_index:
            cv2.circle(overlay, (cx, dot_y), 3, ACCENT, -1, cv2.LINE_AA)
        else:
            cv2.circle(overlay, (cx, dot_y), 2, DIM, -1, cv2.LINE_AA)

    # --- bottom bar: status (left) + controls (right) -----------------
    bar_h = 40
    _rounded_rect(overlay, (20, h - bar_h - 16), (w - 20, h - 16), PANEL_BG, radius=bar_h // 2)

    status = f"Cam {cam_index}  \u00b7  {res[0]}x{res[1]}  \u00b7  {fps:.0f} fps"
    cv2.putText(overlay, status, (40, h - 16 - bar_h // 2 + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, DIM, 1, cv2.LINE_AA)

    controls = "c cam   n/p effect   d debug   q quit"
    (cw, _), _ = cv2.getTextSize(controls, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(overlay, controls, (w - 40 - cw, h - 16 - bar_h // 2 + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, DIM, 1, cv2.LINE_AA)

    # blend only within the panel bounding boxes, so panels read as
    # translucent glass while the rest of the video feed stays untouched
    for (x1, y1), (x2, y2) in [((px, py), (px + pill_w, py + pill_h)),
                                ((20, h - bar_h - 16), (w - 20, h - 16))]:
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
        region = cv2.addWeighted(overlay[y1:y2, x1:x2], 0.82, frame[y1:y2, x1:x2], 0.18, 0)
        frame[y1:y2, x1:x2] = region


def main():
    global SHOW_DEBUG_POLYGON
    print("Scanning for cameras...")
    available = scan_cameras()
    if not available:
        print("No cameras found.")
        return
    print(f"Available cameras: {available}")

    cam_index = available[0]
    cap, w, h = open_camera(cam_index)
    print(f"Using camera {cam_index} at {w}x{h}")

    tracker = HandTracker(max_hands=2)
    pinch_states = {}  # hand slot -> PinchState
    band_physics = TwoHandBandPhysics()

    effect_index = 0
    frame_count = 0
    tick = cv2.getTickCount()
    fps = 0.0
    dt = 1.0 / 30.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera read failed.")
            break

        # timing - used both for FPS display and to drive the band's
        # spring physics so it moves consistently regardless of frame rate
        now = cv2.getTickCount()
        dt = (now - tick) / cv2.getTickFrequency()
        tick = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        frame = cv2.flip(frame, 1)  # mirror for natural interaction
        hands = tracker.process(frame)

        for slot, landmarks in enumerate(hands):
            if slot not in pinch_states:
                pinch_states[slot] = PinchState()

            draw_skeleton(frame, landmarks)

            triggered = pinch_states[slot].update(landmarks)
            if triggered:
                effect_index = (effect_index + 1) % len(EFFECTS)

        # Effect region: if both hands are visible, stretch a band
        # between them (gets longer as your hands move apart). With
        # only one hand, fall back to the per-finger stretch region.
        if len(hands) >= 2:
            polygon = band_physics.update(hands[0], hands[1], dt)
            intensity = max(get_stretch_intensity(hands[0]), get_stretch_intensity(hands[1]))
            if polygon:
                frame = apply_effect(frame, polygon, EFFECTS[effect_index], frame_count, intensity)
                if SHOW_DEBUG_POLYGON:
                    pts = np.array(polygon, dtype=np.int32)
                    cv2.polylines(frame, [pts], True, (0, 255, 0), 1, cv2.LINE_AA)
        else:
            band_physics.reset()  # hands dropped below 2 - don't spring in stale from next reacquire
            if len(hands) == 1:
                landmarks = hands[0]
                polygon = build_stretch_polygon(landmarks)
                intensity = get_stretch_intensity(landmarks)
                frame = apply_effect(frame, polygon, EFFECTS[effect_index], frame_count, intensity)

                if SHOW_DEBUG_POLYGON and polygon:
                    pts = np.array(polygon, dtype=np.int32)
                    hull = cv2.convexHull(pts)
                    cv2.polylines(frame, [hull], True, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.putText(frame, f"stretch: {intensity:.2f}",
                                (landmarks[0][0] - 40, landmarks[0][1] + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        draw_ui(frame, EFFECTS[effect_index], effect_index, cam_index, (w, h), fps)
        cv2.imshow("Hologram Glitch Band", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            SHOW_DEBUG_POLYGON = not SHOW_DEBUG_POLYGON
        elif key == ord('n'):
            effect_index = (effect_index + 1) % len(EFFECTS)
        elif key == ord('p'):
            effect_index = (effect_index - 1) % len(EFFECTS)
        elif key == ord('c'):
            cap.release()
            idx_pos = available.index(cam_index)
            cam_index = available[(idx_pos + 1) % len(available)]
            cap, w, h = open_camera(cam_index)
            print(f"Switched to camera {cam_index} at {w}x{h}")

        frame_count += 1

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
