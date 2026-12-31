from __future__ import annotations

import re
import tempfile
from pathlib import Path

import cv2
import numpy as np

from app.engine import write_image
from app.segmentation import segment_portrait
from app.storage import ObjectStorage

MAX_SOURCE_BYTES = 30 * 1024 * 1024
JOB_ID_RE = re.compile(r"^[a-f0-9]{32}$")


def handler(event):
    """RunPod Serverless handler; fails closed until face parsing is validated."""
    payload = event.get("input", {})
    job_id = str(payload.get("job_id", ""))
    source_key = str(payload.get("source_key", ""))
    if not JOB_ID_RE.fullmatch(job_id):
        raise ValueError("Invalid job_id")
    expected_prefix = f"jobs/{job_id}/source."
    if not source_key.startswith(expected_prefix) or source_key not in {
        expected_prefix + "jpg", expected_prefix + "png"
    }:
        raise ValueError("source_key is not scoped to this job")

    options = payload.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("options must be an object")
    smoothing = float(options.get("skin_smoothing", 0.0))
    if not 0.0 <= smoothing <= 0.12:
        raise ValueError("skin_smoothing must be between 0 and 0.12")
    jpeg_quality = int(options.get("jpeg_quality", 96))
    if not 90 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 90 and 100")

    storage = ObjectStorage()
    with tempfile.TemporaryDirectory() as td:
        source_path = Path(td) / ("source.png" if source_key.endswith(".png") else "source.jpg")
        result_path = Path(td) / "result.jpg"
        storage.download(source_key, source_path)
        if not source_path.is_file() or source_path.stat().st_size == 0:
            raise ValueError("Source object is missing or empty")
        if source_path.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError("Source exceeds worker limit")

        data = source_path.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Worker could not decode source image")
        if image.shape[0] * image.shape[1] > 50_000_000:
            raise ValueError("Source exceeds the 50-megapixel limit")

        # Build masks for diagnostics only. MediaPipe does not distinguish eyes,
        # brows, lips, beard or moustache, so its skin mask is not safe for auto-retouch.
        segmentation = segment_portrait(image)
        protected = cv2.max(
            segmentation["masks"]["hair"],
            cv2.max(segmentation["masks"]["clothes"], segmentation["masks"]["others"]),
        )
        safe_skin_candidate = cv2.bitwise_and(
            segmentation["skin_mask"], cv2.bitwise_not(protected)
        )
        if smoothing > 0:
            raise ValueError(
                "AUTOMATIC_RETOUCH_BLOCKED: facial-feature and facial-hair protection is not validated"
            )

        write_image(result_path, image, jpeg_quality)
        result_key = f"jobs/{job_id}/result.jpg"
        storage.put_file(result_key, result_path, "image/jpeg")
        return {
            "job_id": job_id,
            "result_key": result_key,
            "engine_version": "0.4.2",
            "segmentation_classes": list(segmentation["masks"].keys()),
            "skin_candidate_pixels": int(np.count_nonzero(safe_skin_candidate)),
            "retouch_applied": False,
            "notice": (
                "Original image exported without automatic skin smoothing. "
                "Automatic retouch remains disabled until facial-feature and facial-hair protection passes validation."
            ),
        }
