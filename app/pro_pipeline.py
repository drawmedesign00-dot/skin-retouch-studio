from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import cv2
import numpy as np
try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None

from app.engine import read_image, write_image, _load_mask, _blend, device_info
from app.segmentation import segment_portrait
from app.auto_masks import facial_feature_protection


def _feather(mask: np.ndarray, radius: int = 9) -> np.ndarray:
    radius = int(np.clip(radius, 1, 51))
    if radius % 2 == 0:
        radius += 1
    return cv2.GaussianBlur(mask, (radius, radius), 0)


def propose_masks(source_path: str | Path, threshold: float = 0.55) -> dict[str, Any]:
    """Create reviewable semantic mask proposals; never silently retouch an image."""
    image = read_image(source_path)
    seg = segment_portrait(image, threshold=threshold)
    masks = seg["masks"]
    # The model has six classes only. Keep hair/clothing/background/other pixels
    # out of the proposed skin region. This remains a proposal, not feature parsing.
    excluded = cv2.max(cv2.max(masks["hair"], masks["clothes"]),
                       cv2.max(masks["background"], masks["others"]))
    skin = cv2.bitwise_and(seg["skin_mask"], cv2.bitwise_not(excluded))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    feature_protect, feature_report = facial_feature_protection(image)
    # Strictly exclude feature protection before feathering; no feather spill into protected pixels.
    skin[feature_protect > 8] = 0
    skin = _feather(skin, 7)
    skin[feature_protect > 8] = 0
    preview = image.copy()
    tint = np.zeros_like(image)
    tint[:, :, 1] = 210
    alpha = (skin.astype(np.float32) / 255.0 * 0.32)[:, :, None]
    preview = np.clip(image * (1 - alpha) + tint * alpha, 0, 255).astype(np.uint8)
    red = np.zeros_like(image)
    red[:, :, 2] = 220
    pa = (feature_protect.astype(np.float32) / 255.0 * 0.48)[:, :, None]
    preview = np.clip(preview * (1 - pa) + red * pa, 0, 255).astype(np.uint8)
    return {
        "skin_proposal": skin,
        "protect_proposal": feature_protect,
        "masks": masks,
        "preview": preview,
        "metadata": {
            **seg["metadata"],
            "proposal_pixels": int(np.count_nonzero(skin)),
            "feature_protection": feature_report,
            "warning": "Automatic facial protection covers eyes, brows, lips and nostril detail when FaceMesh succeeds. Beard/moustache, teeth, glasses, jewelry and uncertain boundaries still require review. This is not a measured 90% accuracy claim.",
        },
    }


def _frequency_refine_gpu(image: np.ndarray, amount: float, texture_strength: float, alpha: np.ndarray) -> tuple[np.ndarray, str]:
    """Memory-bounded CUDA Gaussian frequency separation with CPU fallback."""
    if torch is not None and torch.cuda.is_available():
        device = torch.device("cuda:0")
        h, w = image.shape[:2]
        halo = 45  # combined receptive radius: 15 + 30
        padded_np = cv2.copyMakeBorder(image, halo, halo, halo, halo, cv2.BORDER_REFLECT_101)
        output = np.empty_like(image)
        with torch.inference_mode():
            coords = torch.arange(-15, 16, device=device, dtype=torch.float32)
            k1 = torch.exp(-(coords ** 2) / (2 * 7.0 ** 2)); k1 /= k1.sum()
            kernel1 = torch.outer(k1, k1).expand(3, 1, -1, -1).contiguous()
            coords2 = torch.arange(-30, 31, device=device, dtype=torch.float32)
            k2 = torch.exp(-(coords2 ** 2) / (2 * 18.0 ** 2)); k2 /= k2.sum()
            kernel2 = torch.outer(k2, k2).expand(3, 1, -1, -1).contiguous()
            rows = 192
            for y0 in range(0, h, rows):
                y1 = min(h, y0 + rows)
                # Tile includes the exact halo required by both Gaussian convolutions.
                tile_np = padded_np[y0:y1 + 2 * halo, :, :]
                tile = torch.from_numpy(tile_np).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
                low = F.conv2d(tile, kernel1, groups=3)
                high = tile[:, :, 15:-15, 15:-15] - low
                low_padded = F.pad(low, (30, 30, 30, 30), mode="reflect")
                low_soft = F.conv2d(low_padded, kernel2, groups=3)
                # The combined 45 px halo leaves the requested core at offset 30
                # in the first-convolution result (the second convolution is padded).
                y_start = 30
                low_c = low[:, :, y_start:y_start + (y1-y0), y_start:y_start + w]
                high_c = high[:, :, y_start:y_start + (y1-y0), y_start:y_start + w]
                soft_c = low_soft[:, :, y_start:y_start + (y1-y0), y_start:y_start + w]
                recombined = (low_c + (soft_c - low_c) * amount + high_c * (texture_strength - 1.0)).clamp(0, 255)
                a = torch.from_numpy(alpha[y0:y1]).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
                original_tile = torch.from_numpy(image[y0:y1]).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
                out = (original_tile * (1.0 - a) + recombined * a).clamp(0, 255)
                output[y0:y1] = out.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()
        return output, "cuda:0 (tiled)"
    f = image.astype(np.float32)
    low = cv2.GaussianBlur(f, (0, 0), sigmaX=7.0, sigmaY=7.0)
    high = f - low
    low_soft = cv2.bilateralFilter(np.clip(low, 0, 255).astype(np.uint8), 0, 22, 9).astype(np.float32)
    recombined = np.clip(low + (low_soft - low) * amount + high * (texture_strength - 1.0), 0, 255)
    return np.clip(f * (1 - alpha) + recombined * alpha, 0, 255).astype(np.uint8), "cpu-opencv"


def professional_retouch(
    source_path: str | Path,
    output_path: str | Path,
    *,
    approved_skin_mask_path: str | Path,
    protected_mask_path: str | Path | None = None,
    blemish_mask_path: str | Path | None = None,
    smoothing: float = 0.18,
    texture: float = 1.0,
    blemish_radius: float = 3.0,
    jpeg_quality: int = 98,
) -> dict[str, Any]:
    """Non-generative frequency-separation-style retouch using user-approved masks.

    Texture preservation is explicit: high-frequency detail is retained while only
    the low-frequency layer is softened. All retouch is clipped to approved skin.
    """
    source_path = Path(source_path)
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    original = read_image(source_path)
    h, w = original.shape[:2]
    skin = _load_mask(approved_skin_mask_path, (h, w))
    protected = _load_mask(protected_mask_path, (h, w))
    blemish = _load_mask(blemish_mask_path, (h, w))
    skin = cv2.bitwise_and(skin, cv2.bitwise_not(protected))
    # Blemish inpainting is restricted to the approved skin area.
    blemish = cv2.bitwise_and(blemish, skin)
    result = original.copy()
    operations: list[str] = []
    if np.any(blemish):
        result = cv2.inpaint(result, blemish, float(np.clip(blemish_radius, 1, 8)), cv2.INPAINT_TELEA)
        operations.append("manual, skin-clipped blemish inpainting")

    amount = float(np.clip(smoothing, 0.0, 0.45))
    texture_strength = float(np.clip(texture, 0.5, 1.25))
    if amount > 0 and np.any(skin):
        # Frequency separation: isolate high-frequency texture, soften low-frequency
        # color variation, then recombine with user-adjustable texture retention.
        # Feather edges without ever spilling into unapproved/protected pixels.
        alpha = (_feather(skin, 11).astype(np.float32) / 255.0)
        alpha *= (skin > 0).astype(np.float32)
        alpha = alpha[:, :, None]
        result, frequency_backend = _frequency_refine_gpu(result, amount, texture_strength, alpha)
        operations.append(f"frequency-separated texture-preserving refinement ({frequency_backend})")
    else:
        frequency_backend = "not-needed"

    export = write_image(output_path, result, jpeg_quality)
    diff = cv2.absdiff(original, result)
    changed = np.any(diff > 2, axis=2)
    outside = (skin == 0) | (protected > 0)
    gpu = device_info()
    return {
        "export": export,
        "operations": operations,
        "processing": {
            "device_report": gpu,
            "frequency_backend": frequency_backend,
            "note": "CUDA-enabled PyTorch accelerates frequency separation when available. MediaPipe segmentation and blemish inpainting remain CPU operations; CPU fallback is automatic.",
        },
        "mask_safety": {
            "approved_skin_pixels": int(np.count_nonzero(skin)),
            "protected_pixels": int(np.count_nonzero(protected)),
            "blemish_pixels_after_skin_clip": int(np.count_nonzero(blemish)),
        },
        "quality_checks": {
            "dimensions_preserved": export["width"] == w and export["height"] == h,
            "source_unchanged": hashlib.sha256(source_path.read_bytes()).hexdigest() == source_hash,
            "pixels_changed_outside_skin_or_inside_protection": int(np.count_nonzero(changed & outside)),
            "visual_review_required": True,
        },
        "notice": "Mask-driven, non-generative retouch. Inspect face features, facial hair and skin edges at 100–200%. Automated checks cannot certify identity or professional quality.",
    }
