from __future__ import annotations

from pathlib import Path
import hashlib
import os
import urllib.request
from typing import Any

import cv2
import numpy as np

MODEL_FILENAME = "selfie_multiclass_256x256.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
)
MODEL_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
CLASS_NAMES = ("background", "hair", "body_skin", "face_skin", "clothes", "others")


def model_path() -> Path:
    configured = os.environ.get("SKIN_RETOUCH_SEGMENTATION_MODEL", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / "models" / MODEL_FILENAME


def verify_model(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Segmentation model not found: {p}. Run scripts\\download_segmentation_model.ps1."
        )
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError(
            "Segmentation model SHA-256 mismatch. The file may be corrupt or replaced; "
            "delete it and run scripts\\download_segmentation_model.ps1 again."
        )
    return {"path": str(p), "sha256": digest, "verified": True}


def segment_portrait(image_bgr: np.ndarray, *, threshold: float = 0.50) -> dict[str, Any]:
    """Run MediaPipe multiclass segmentation and return full-resolution class masks.

    MediaPipe Tasks currently runs this Python model on CPU in this application.
    It is independent of the PyTorch CUDA acceleration used by existing retouch ops.
    """
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image")
    threshold = float(np.clip(threshold, 0.05, 0.95))
    path = model_path()
    verification = verify_model(path)

    try:
        import mediapipe as mp
    except Exception as exc:
        raise RuntimeError(
            "MediaPipe is not installed. Run scripts\\install_windows.ps1 to install v0.3 dependencies."
        ) from exc

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        output_category_mask=False,
        output_confidence_masks=True,
    )
    with mp.tasks.vision.ImageSegmenter.create_from_options(options) as runner:
        result = runner.segment(mp_image)

    if not result.confidence_masks or len(result.confidence_masks) != len(CLASS_NAMES):
        raise RuntimeError(
            f"Unexpected segmentation output: expected {len(CLASS_NAMES)} class masks."
        )

    height, width = image_bgr.shape[:2]
    masks: dict[str, np.ndarray] = {}
    for name, confidence_image in zip(CLASS_NAMES, result.confidence_masks):
        confidence = np.asarray(confidence_image.numpy_view(), dtype=np.float32)
        if confidence.ndim == 3:
            confidence = confidence.squeeze()
        if confidence.ndim != 2:
            raise RuntimeError(f"Invalid confidence mask shape for class {name}: {confidence.shape}")
        confidence = cv2.resize(confidence, (width, height), interpolation=cv2.INTER_LINEAR)
        masks[name] = np.where(confidence >= threshold, 255, 0).astype(np.uint8)

    # Retouch-eligible skin combines face and body skin only. Facial features and
    # facial hair are not separate model classes and must be protected manually.
    skin = cv2.max(masks["face_skin"], masks["body_skin"])
    return {
        "masks": masks,
        "skin_mask": skin,
        "metadata": {
            "model": MODEL_FILENAME,
            "model_license": "Apache-2.0 (upstream Google model card)",
            "model_sha256_verified": True,
            "model_sha256": verification["sha256"],
            "input_size": "256x256",
            "threshold": threshold,
            "classes": list(CLASS_NAMES),
            "inference_backend": "MediaPipe CPU",
            "limitations": [
                "This model does not separately identify eyes, eyebrows, lips, beard or moustache.",
                "Do not treat the generated skin mask as final without visual review.",
                "The model card reports lower IoU for Monk Skin Tone 9-10 than its best-performing groups.",
                "The output is not a pixel-perfect or identity-preservation guarantee.",
            ],
        },
    }
