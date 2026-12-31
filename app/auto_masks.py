from __future__ import annotations
import cv2
import numpy as np

# FaceMesh landmark loops (MediaPipe 468-point topology).
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78]
LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW = [336, 296, 334, 293, 300, 285, 295, 282, 283, 276]


def _poly(mask: np.ndarray, landmarks, indices, w: int, h: int, pad: int = 0):
    pts = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in indices], np.int32)
    if len(pts) >= 3:
        feature = np.zeros_like(mask)
        cv2.fillPoly(feature, [pts], 255)
        if pad > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
            feature = cv2.dilate(feature, k)
        cv2.bitwise_or(mask, feature, dst=mask)


def facial_feature_protection(image_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Conservatively protect eyes, brows and lips. Returns zero mask if FaceMesh unavailable/no face."""
    h, w = image_bgr.shape[:2]
    protect = np.zeros((h, w), np.uint8)
    try:
        import mediapipe as mp
        mesh_api = mp.solutions.face_mesh
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        with mesh_api.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                               min_detection_confidence=0.55) as mesh:
            result = mesh.process(rgb)
        if not result.multi_face_landmarks:
            return protect, {"available": True, "face_found": False, "features": []}
        lm = result.multi_face_landmarks[0].landmark
        # Padding scales with image dimensions, keeping the protect boundaries conservative.
        pad = max(2, int(round(min(w, h) * 0.006)))
        for loop in (LEFT_EYE, RIGHT_EYE, OUTER_LIPS, LEFT_BROW, RIGHT_BROW):
            _poly(protect, lm, loop, w, h, pad)
        # Protect nostril openings and alar crease details, not the whole nose.
        for idx in (1, 2, 98, 327):
            x, y = int(lm[idx].x * w), int(lm[idx].y * h)
            r = max(2, int(round(min(w, h) * 0.008)))
            cv2.circle(protect, (x, y), r, 255, -1)
        protect = cv2.GaussianBlur(protect, (0, 0), max(0.7, min(w, h) * 0.0015))
        return protect, {"available": True, "face_found": True,
                         "features": ["eyes", "eyebrows", "lips", "nostril_detail"],
                         "note": "Facial hair is not reliably classified by FaceMesh; inspect and protect beard/moustache before retouch."}
    except Exception as exc:
        return protect, {"available": False, "face_found": False, "features": [],
                         "warning": f"Face landmark protection unavailable: {type(exc).__name__}: {exc}"}
