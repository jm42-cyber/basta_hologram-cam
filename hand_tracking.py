"""
hand_tracking.py
Uses MediaPipe's new Tasks API (HandLandmarker) since newer mediapipe
releases (0.10.30+) removed the old mp.solutions.hands shortcut.
Requires a downloaded hand_landmarker.task model file (see
download_model.py).
"""

import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

# Finger landmark indices (same topology as before - unchanged in the new API)
WRIST = 0
THUMB_MCP, THUMB_TIP = 2, 4
INDEX_MCP, INDEX_TIP = 5, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
RING_MCP, RING_TIP = 13, 16
PINKY_MCP, PINKY_TIP = 17, 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]

FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_MCPS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]


class HandTracker:
    def __init__(self, max_hands=2, detection_conf=0.5, tracking_conf=0.5, model_path=MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Missing model file: {model_path}\n"
                "Run 'python download_model.py' first to fetch hand_landmarker.task."
            )

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def process(self, frame_bgr):
        """Returns a list of hands, each a dict of {landmark_index: (x_px, y_px, z)}."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires monotonically increasing timestamps
        self._timestamp_ms += 33  # ~30fps step; exact value doesn't matter much
        result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

        hands_out = []
        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                pts = {}
                for idx, lm in enumerate(hand_landmarks):
                    pts[idx] = (int(lm.x * w), int(lm.y * h), lm.z)
                hands_out.append(pts)
        return hands_out

    def close(self):
        self.landmarker.close()


def draw_skeleton(frame, landmarks, color=(255, 255, 255), dot_color=(60, 60, 255)):
    """Stylized skeleton: thin lines + small glowing dots at joints."""
    for a, b in HAND_CONNECTIONS:
        if a in landmarks and b in landmarks:
            pa = (landmarks[a][0], landmarks[a][1])
            pb = (landmarks[b][0], landmarks[b][1])
            cv2.line(frame, pa, pb, color, 1, cv2.LINE_AA)

    for idx, (x, y, _z) in landmarks.items():
        cv2.circle(frame, (x, y), 5, dot_color, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 2, (255, 255, 255), -1, cv2.LINE_AA)
