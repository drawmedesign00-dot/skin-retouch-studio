from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import cv2
import numpy as np

try:
    import torch
except Exception:  # Torch is optional; CPU processing remains available.
    torch = None


def device_info() -> dict[str, Any]:
    """Report the actual tensor device available to the engine."""
    if torch is None:
        return {"torch_available": False, "cuda_available": False, "device": "cpu", "gpu": None, "vram_gb": None}
    cuda = bool(torch.cuda.is_available())
    if not cuda:
        return {"torch_available": True, "cuda_available": False, "device": "cpu", "gpu": None, "vram_gb": None}
    props = torch.cuda.get_device_properties(0)
    return {
        "torch_available": True,
        "cuda_available": True,
        "device": "cuda:0",
        "gpu": torch.cuda.get_device_name(0),
        "vram_gb": round(props.total_memory / (1024 ** 3), 2),
    }


def read_image(path: str | Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    raw = np.fromfile(str(p), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        # Pillow AVIF plugin is optional; installed by the Windows setup for modern phone photos.
        try:
            import pillow_avif  # noqa: F401
            from PIL import Image
            with Image.open(p) as pil:
                image = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError("Unsupported or corrupt image. Use PNG/JPEG, or install pillow-avif-plugin for AVIF.") from exc
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Unsupported or corrupt image. Use a valid RGB portrait image.")
    return image


def write_image(path: str | Path, image: np.ndarray, quality: int = 96) -> dict[str, Any]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Output extension must be .png, .jpg or .jpeg")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Output image must be an 8-bit, three-channel BGR image")
    params = [cv2.IMWRITE_PNG_COMPRESSION, 3] if ext == ".png" else [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 1, 100))]
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError("Image encoder failed")
    encoded.tofile(str(p))
    check = read_image(p)
    if check.shape != image.shape:
        raise RuntimeError("Export verification failed: image dimensions or channels changed")
    return {"path": str(p.resolve()), "width": int(check.shape[1]), "height": int(check.shape[0]), "format": ext.lstrip("."), "bytes": p.stat().st_size, "verified": True}


def _detect_faces(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return []
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]


def inspect(path: str | Path) -> dict[str, Any]:
    image = read_image(path)
    p = Path(path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = _detect_faces(gray)
    return {
        "image": {"width": int(image.shape[1]), "height": int(image.shape[0]), "channels": int(image.shape[2]), "format": p.suffix.lower().lstrip("."), "file_bytes": p.stat().st_size},
        "faces": [{"x": x, "y": y, "width": w, "height": h} for x, y, w, h in faces],
        "face_detector": "OpenCV Haar cascade (coarse detection; not identity verification)",
        "mean_luminance": round(float(gray.mean()), 2),
        "clipped_highlights_pct": round(float((gray >= 250).mean() * 100), 3),
        "clipped_shadows_pct": round(float((gray <= 5).mean() * 100), 3),
        "warning": "Face boxes are approximate. Review masks manually. Identity preservation is not automatically certified.",
    }


def create_skin_mask(path: str | Path) -> np.ndarray:
    """Create a conservative heuristic proposal mask, not semantic segmentation."""
    image = read_image(path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = _detect_faces(gray)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    sat, value = hsv[:, :, 1], hsv[:, :, 2]
    chroma = ((cr >= 132) & (cr <= 180) & (cb >= 70) & (cb <= 140) & (value > 35) & (sat > 12)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    for x, y, w, h in faces:
        roi = np.zeros(gray.shape, dtype=np.uint8)
        cv2.ellipse(roi, (int(x + w * .5), int(y + h * .55)), (max(1, int(w * .39)), max(1, int(h * .43))), 0, 0, 360, 255, -1)
        candidate = cv2.bitwise_and(roi, chroma)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
        candidate = cv2.GaussianBlur(candidate, (5, 5), 0)
        mask = cv2.max(mask, candidate)
    return mask


def _load_mask(mask_path: str | Path | None, shape: tuple[int, int]) -> np.ndarray:
    if mask_path is None:
        return np.zeros(shape, dtype=np.uint8)
    p = Path(mask_path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    raw = np.fromfile(str(p), dtype=np.uint8)
    mask = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("Mask must be a readable PNG/JPEG")
    if mask.shape != shape:
        raise ValueError(f"Mask dimensions {mask.shape[1]}x{mask.shape[0]} do not match image {shape[1]}x{shape[0]}")
    return mask


def _blend(original: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, str]:
    """Mask blend in bounded row chunks; uses CUDA when available, otherwise NumPy."""
    if torch is None or not torch.cuda.is_available():
        alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
        out = original.astype(np.float32) * (1.0 - alpha) + edited.astype(np.float32) * alpha
        return np.clip(out, 0, 255).astype(np.uint8), "cpu-numpy"
    h = original.shape[0]
    output = np.empty_like(original)
    # Chunking limits temporary VRAM use for large portraits.
    rows = max(64, min(512, int(2_000_000 / max(1, original.shape[1]))))
    with torch.inference_mode():
        for y in range(0, h, rows):
            y2 = min(h, y + rows)
            a = torch.from_numpy(original[y:y2]).to("cuda", dtype=torch.float32)
            b = torch.from_numpy(edited[y:y2]).to("cuda", dtype=torch.float32)
            m = torch.from_numpy(mask[y:y2]).to("cuda", dtype=torch.float32).unsqueeze(-1).div_(255.0)
            blended = torch.lerp(a, b, m).clamp_(0, 255).to(torch.uint8)
            output[y:y2] = blended.cpu().numpy()
    return output, "cuda:0"


def _tone_adjust(image: np.ndarray, exposure_ev: float, contrast: float, warmth: float) -> tuple[np.ndarray, str]:
    ev = float(np.clip(exposure_ev, -1.0, 1.0))
    con = float(np.clip(contrast, 0.8, 1.2))
    warm = float(np.clip(warmth, -12, 12))
    if torch is not None and torch.cuda.is_available():
        output = np.empty_like(image)
        rows = max(64, min(512, int(2_000_000 / max(1, image.shape[1]))))
        with torch.inference_mode():
            for y in range(0, image.shape[0], rows):
                y2 = min(image.shape[0], y + rows)
                t = torch.from_numpy(image[y:y2]).to("cuda", dtype=torch.float32)
                t = (t - 127.5).mul_(con).add_(127.5).mul_(2.0 ** ev)
                t[:, :, 2].add_(warm)
                t[:, :, 0].sub_(warm)
                output[y:y2] = t.clamp_(0, 255).to(torch.uint8).cpu().numpy()
        return output, "cuda:0"
    f = image.astype(np.float32)
    f = (f - 127.5) * con + 127.5
    f *= 2.0 ** ev
    f[:, :, 2] += warm
    f[:, :, 0] -= warm
    return np.clip(f, 0, 255).astype(np.uint8), "cpu-numpy"


def retouch(
    source_path: str | Path,
    output_path: str | Path,
    *,
    skin_mask_path: str | Path | None = None,
    protected_mask_path: str | Path | None = None,
    blemish_mask_path: str | Path | None = None,
    dodge_mask_path: str | Path | None = None,
    burn_mask_path: str | Path | None = None,
    skin_smoothing: float = 0.12,
    blemish_inpaint_radius: float = 3.0,
    exposure_ev: float = 0.0,
    contrast: float = 1.0,
    warmth: float = 0.0,
    dodge_amount: float = 0.025,
    burn_amount: float = 0.025,
    jpeg_quality: int = 96,
) -> dict[str, Any]:
    """Conservative mask-driven retouching; no facial content is generated."""
    source = Path(source_path)
    source_hash_before = hashlib.sha256(source.read_bytes()).hexdigest()
    original = read_image(source)
    h, w = original.shape[:2]
    sm = _load_mask(skin_mask_path, (h, w))
    protected = _load_mask(protected_mask_path, (h, w))
    if np.any(protected):
        sm = cv2.bitwise_and(sm, cv2.bitwise_not(protected))
    bm = _load_mask(blemish_mask_path, (h, w))
    dm = _load_mask(dodge_mask_path, (h, w))
    rm = _load_mask(burn_mask_path, (h, w))
    result = original.copy()
    operations: list[str] = []
    tensor_backends: set[str] = set()

    if np.any(bm):
        result = cv2.inpaint(result, bm, float(np.clip(blemish_inpaint_radius, 1, 10)), cv2.INPAINT_TELEA)
        operations.append("manual-mask blemish inpainting (OpenCV CPU)")

    smooth = float(np.clip(skin_smoothing, 0.0, 0.35))
    if smooth > 0 and np.any(sm):
        # Low-frequency adjustment while retaining the original signed high-frequency detail.
        source_float = result.astype(np.float32)
        low = cv2.GaussianBlur(source_float, (0, 0), sigmaX=8.0, sigmaY=8.0)
        high = source_float - low
        softened_low = cv2.addWeighted(low, 0.88, cv2.GaussianBlur(low, (0, 0), 18.0), 0.12, 0)
        texture_preserved = np.clip(softened_low + high, 0, 255).astype(np.uint8)
        result, backend = _blend(result, texture_preserved, (sm.astype(np.float32) * smooth).astype(np.uint8))
        tensor_backends.add(backend)
        operations.append("low-frequency skin smoothing with retained high-frequency layer (blur CPU; blend may use CUDA)")

    if exposure_ev != 0 or contrast != 1 or warmth != 0:
        result, backend = _tone_adjust(result, exposure_ev, contrast, warmth)
        tensor_backends.add(backend)
        operations.append("global exposure/contrast/warmth adjustment")

    if np.any(dm) and dodge_amount > 0:
        lift = float(np.clip(dodge_amount, 0, 0.08))
        bright = np.clip(result.astype(np.float32) * (1 + lift), 0, 255).astype(np.uint8)
        result, backend = _blend(result, bright, dm)
        tensor_backends.add(backend)
        operations.append("manual-mask dodge")
    if np.any(rm) and burn_amount > 0:
        dark = np.clip(result.astype(np.float32) * (1 - float(np.clip(burn_amount, 0, 0.08))), 0, 255).astype(np.uint8)
        result, backend = _blend(result, dark, rm)
        tensor_backends.add(backend)
        operations.append("manual-mask burn")

    export = write_image(output_path, result, jpeg_quality)
    changed = cv2.absdiff(original, result)
    changed_pixels = float(np.any(changed > 2, axis=2).mean() * 100)
    source_hash_after = hashlib.sha256(source.read_bytes()).hexdigest()
    gpu = device_info()
    return {
        "export": export,
        "operations": operations,
        "processing": {
            "opencv_operations": "CPU",
            "tensor_backend_used": sorted(tensor_backends) if tensor_backends else ["not-needed"],
            "cuda_available": gpu["cuda_available"],
            "gpu": gpu["gpu"],
            "note": "CUDA accelerates supported tensor blending and tone operations only. OpenCV detection, blur and inpainting remain CPU operations.",
        },
        "mask_safety": {
            "protected_mask_supplied": protected_mask_path is not None,
            "protected_pixels_excluded": int(np.count_nonzero(protected)),
            "skin_mask_pixels_after_protection": int(np.count_nonzero(sm)),
        },
        "quality_checks": {
            "dimensions_match_source": export["width"] == w and export["height"] == h,
            "source_file_untouched": source_hash_before == source_hash_after,
            "changed_pixels_pct": round(changed_pixels, 3),
            "mask_dimensions_validated": True,
            "identity_preservation_verified": False,
            "visual_artifact_review_required": True,
        },
        "notice": "Non-generative, mask-driven classical retouching. Skin masks require manual review. Automated checks cannot certify identity, naturalness, or absence of artifacts.",
    }
