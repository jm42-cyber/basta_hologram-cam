"""
effects.py
All visual effects. Every effect is applied ONLY inside the mask built
from the stretch polygon (see gestures.build_stretch_polygon), so the
effect appears to emanate from / trail off the hand and fingers.

Each effect function has the signature:
    effect_fn(frame, polygon, frame_count, intensity) -> frame
"""

import cv2
import numpy as np
import math

EFFECTS = [
    "hologram",
    "particle_trail",
    "chromatic_aberration",
    "starfield",
    "plasma",
    "wireframe_3d",
    "energy_pulse",
    "datamosh",
    "night_vision",
    "noir",
    "duotone",
]

# persistent particle state for particle_trail (kept simple/global per-hand-slot)
_particles = []


def _polygon_mask_and_bbox(frame, polygon):
    h, w = frame.shape[:2]
    if not polygon or len(polygon) < 3:
        return None, None

    pts = np.array(polygon, dtype=np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    # feather the edges a bit so the effect doesn't look hard-clipped
    mask = cv2.GaussianBlur(mask, (15, 15), 0)

    x, y, bw, bh = cv2.boundingRect(pts)
    # pad the bbox to cover the blur's feather halo (~kernel/2 px), so the
    # downstream blend - which only touches pixels inside this bbox - doesn't
    # clip the soft edge into a visible hard seam
    pad = 8
    x, y = max(x - pad, 0), max(y - pad, 0)
    bw = min(bw + 2 * pad, w - x)
    bh = min(bh + 2 * pad, h - y)
    if bw <= 0 or bh <= 0:
        return None, None
    return mask, (x, y, bw, bh)


def _blend_with_mask(frame, processed, mask, bbox):
    """
    Alpha-blends `processed` over `frame` using `mask`, restricted to `bbox`.
    Effects only ever change pixels inside their polygon's bounding box, so
    doing the float32 conversion + blend math on the full frame every call
    (the old behavior) was pure wasted work outside that box - and was the
    single biggest per-frame cost once a hand was on screen. Slicing to
    bbox first cuts that work down to just the region that actually changed.
    """
    x, y, w, h = bbox
    mask_crop = (mask[y:y + h, x:x + w].astype(np.float32) / 255.0)[..., None]
    frame_roi = frame[y:y + h, x:x + w].astype(np.float32)
    processed_roi = processed[y:y + h, x:x + w].astype(np.float32)
    blended = frame_roi * (1 - mask_crop) + processed_roi * mask_crop
    frame[y:y + h, x:x + w] = blended.astype(np.uint8)
    return frame


def hologram(frame, polygon, frame_count, intensity):
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None:
        return frame
    x, y, w, h = bbox
    roi = frame[y:y + h, x:x + w].copy()

    tint = np.zeros_like(roi)
    tint[:, :] = (255, 200, 40)  # cyan-ish tint in BGR
    roi = cv2.addWeighted(roi, 0.55, tint, 0.45, 0)

    # scanlines
    for row in range(0, h, 4):
        roi[row:row + 1, :] = (roi[row:row + 1, :] * 0.6).astype(np.uint8)

    # sweeping scan bar
    sweep_y = int((frame_count * 6) % max(h, 1))
    if 0 <= sweep_y < h:
        band = roi[max(sweep_y - 2, 0):sweep_y + 2, :]
        band[:] = np.clip(band.astype(np.int16) + 80, 0, 255).astype(np.uint8)

    processed = frame.copy()
    processed[y:y + h, x:x + w] = roi
    return _blend_with_mask(frame, processed, mask, bbox)


def particle_trail(frame, polygon, frame_count, intensity):
    global _particles
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None or not polygon:
        return frame

    # spawn a few particles along the outer polygon edge each frame
    spawn_count = 2 + int(intensity * 6)
    for _ in range(spawn_count):
        px, py = polygon[np.random.randint(len(polygon))]
        _particles.append({
            "x": float(px), "y": float(py),
            "vx": np.random.uniform(-1.2, 1.2),
            "vy": np.random.uniform(-2.2, -0.4),
            "life": 1.0,
        })

    overlay = frame.copy()
    alive = []
    for p in _particles:
        p["x"] += p["vx"]
        p["y"] += p["vy"]
        p["life"] -= 0.03
        if p["life"] > 0:
            alive.append(p)
            color = (255, 180, 60)  # glowing cyan-orange spark (BGR)
            radius = max(1, int(3 * p["life"]))
            cv2.circle(overlay, (int(p["x"]), int(p["y"])), radius, color, -1, cv2.LINE_AA)
    _particles = alive[-300:]  # cap memory

    return cv2.addWeighted(frame, 1.0, overlay, 0.9, 0)


def chromatic_aberration(frame, polygon, frame_count, intensity):
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None:
        return frame
    x, y, w, h = bbox
    roi = frame[y:y + h, x:x + w]

    shift = 3 + int(intensity * 6)
    b, g, r = cv2.split(roi)
    b = np.roll(b, shift, axis=1)
    r = np.roll(r, -shift, axis=1)
    shifted = cv2.merge([b, g, r])

    processed = frame.copy()
    processed[y:y + h, x:x + w] = shifted
    return _blend_with_mask(frame, processed, mask, bbox)


def starfield(frame, polygon, frame_count, intensity):
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None:
        return frame
    x, y, w, h = bbox

    space = np.zeros((h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(frame_count // 2)  # semi-stable twinkle
    n_stars = int(60 + intensity * 120)
    xs = rng.integers(0, max(w, 1), n_stars)
    ys = rng.integers(0, max(h, 1), n_stars)
    for sx, sy in zip(xs, ys):
        brightness = int(rng.integers(120, 255))
        cv2.circle(space, (int(sx), int(sy)), 1, (brightness,) * 3, -1)

    processed = frame.copy()
    processed[y:y + h, x:x + w] = space
    return _blend_with_mask(frame, processed, mask, bbox)


def plasma(frame, polygon, frame_count, intensity):
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None:
        return frame
    x, y, w, h = bbox
    if w < 2 or h < 2:
        return frame

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = frame_count * 0.08
    v = (np.sin(xx * 0.06 + t) + np.sin(yy * 0.06 + t * 1.3) +
         np.sin((xx + yy) * 0.04 + t * 0.7)) / 3.0
    v = (v + 1) / 2  # 0..1

    r = (128 + 127 * np.sin(v * 6.28 + 0)).astype(np.uint8)
    g = (128 + 127 * np.sin(v * 6.28 + 2.1)).astype(np.uint8)
    b = (128 + 127 * np.sin(v * 6.28 + 4.2)).astype(np.uint8)
    plasma_img = cv2.merge([b, g, r])

    roi = frame[y:y + h, x:x + w]
    blended = cv2.addWeighted(roi, 0.35, plasma_img, 0.65, 0)

    processed = frame.copy()
    processed[y:y + h, x:x + w] = blended
    return _blend_with_mask(frame, processed, mask, bbox)


def wireframe_3d(frame, polygon, frame_count, intensity):
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None:
        return frame
    x, y, w, h = bbox
    roi = frame[y:y + h, x:x + w]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    edges = cv2.dilate(edges, None, iterations=1)

    wire = np.zeros_like(roi)
    wire[edges > 0] = (255, 220, 60)  # glowing cyan lines
    wire = cv2.GaussianBlur(wire, (3, 3), 0)

    processed = frame.copy()
    processed[y:y + h, x:x + w] = wire
    return _blend_with_mask(frame, processed, mask, bbox)


def energy_pulse(frame, polygon, frame_count, intensity):
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None or not polygon:
        return frame
    x, y, w, h = bbox
    cx = int(np.mean([p[0] for p in polygon]))
    cy = int(np.mean([p[1] for p in polygon]))

    overlay = frame.copy()
    max_r = max(w, h)
    n_rings = 3
    for i in range(n_rings):
        r = int(((frame_count * 8 + i * (max_r / n_rings)) % max_r))
        alpha = 1.0 - (r / max_r)
        if alpha <= 0:
            continue
        color = (255, 160, 40)
        cv2.circle(overlay, (cx, cy), r, color, 2, cv2.LINE_AA)

    processed = cv2.addWeighted(frame, 1.0, overlay, 0.8, 0)
    return _blend_with_mask(frame, processed, mask, bbox)


def datamosh(frame, polygon, frame_count, intensity):
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None:
        return frame
    x, y, w, h = bbox
    if h < 4:
        return frame
    roi = frame[y:y + h, x:x + w].copy()

    band_h = max(4, h // 12)
    for row in range(0, h, band_h):
        if np.random.random() < 0.5:
            shift = np.random.randint(-15, 15)
            roi[row:row + band_h] = np.roll(roi[row:row + band_h], shift, axis=1)

    processed = frame.copy()
    processed[y:y + h, x:x + w] = roi
    return _blend_with_mask(frame, processed, mask, bbox)


def night_vision(frame, polygon, frame_count, intensity):
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None:
        return frame
    x, y, w, h = bbox
    roi = frame[y:y + h, x:x + w]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # boost contrast like image-intensifier tubes

    nv = np.zeros_like(roi)
    nv[:, :, 1] = gray  # green channel only (BGR order)

    grain = np.random.randint(0, 45, (h, w), dtype=np.uint8)
    nv[:, :, 1] = cv2.add(nv[:, :, 1], grain)

    # vignette - darker toward the edges, classic NVG look
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (math.hypot(cx, cy) + 1e-5)
    vignette = np.clip(1.25 - dist, 0, 1)
    nv = (nv.astype(np.float32) * vignette[..., None]).astype(np.uint8)

    processed = frame.copy()
    processed[y:y + h, x:x + w] = nv
    return _blend_with_mask(frame, processed, mask, bbox)


def noir(frame, polygon, frame_count, intensity):
    """High-contrast black & white with film grain and a soft vignette."""
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None:
        return frame
    x, y, w, h = bbox
    roi = frame[y:y + h, x:x + w]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.35, beta=-25)  # punchy contrast

    grain = np.random.randint(-18, 18, (h, w)).astype(np.int16)
    gray = np.clip(gray.astype(np.int16) + grain, 0, 255).astype(np.uint8)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (math.hypot(cx, cy) + 1e-5)
    vignette = np.clip(1.15 - 0.5 * dist, 0, 1)
    gray = (gray.astype(np.float32) * vignette).astype(np.uint8)

    bw = cv2.merge([gray, gray, gray])
    processed = frame.copy()
    processed[y:y + h, x:x + w] = bw
    return _blend_with_mask(frame, processed, mask, bbox)


def duotone(frame, polygon, frame_count, intensity):
    """Instagram-style two-color grade: shadows -> one color, highlights -> another."""
    mask, bbox = _polygon_mask_and_bbox(frame, polygon)
    if mask is None:
        return frame
    x, y, w, h = bbox
    roi = frame[y:y + h, x:x + w]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    shadow_color = np.array([110, 20, 90], dtype=np.float32)     # BGR - deep violet
    highlight_color = np.array([235, 220, 70], dtype=np.float32)  # BGR - warm cyan/gold

    duo = (shadow_color[None, None, :] * (1 - gray[..., None]) +
           highlight_color[None, None, :] * gray[..., None])
    duo = np.clip(duo, 0, 255).astype(np.uint8)

    processed = frame.copy()
    processed[y:y + h, x:x + w] = duo
    return _blend_with_mask(frame, processed, mask, bbox)


EFFECT_FUNCS = {
    "hologram": hologram,
    "particle_trail": particle_trail,
    "chromatic_aberration": chromatic_aberration,
    "starfield": starfield,
    "plasma": plasma,
    "wireframe_3d": wireframe_3d,
    "energy_pulse": energy_pulse,
    "datamosh": datamosh,
    "night_vision": night_vision,
    "noir": noir,
    "duotone": duotone,
}


def apply_effect(frame, polygon, effect_name, frame_count, intensity=0.5):
    fn = EFFECT_FUNCS.get(effect_name)
    if fn is None or polygon is None:
        return frame
    return fn(frame, polygon, frame_count, intensity)
