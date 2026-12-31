from pathlib import Path
import cv2
import numpy as np
import pytest
from app.pro_pipeline import professional_retouch


def test_pro_retouch_preserves_pixels_outside_approved_mask(tmp_path):
    src, skin, protect, out = [tmp_path / n for n in ("src.png", "skin.png", "protect.png", "out.png")]
    rng = np.random.default_rng(3)
    image = rng.integers(40, 210, (80, 90, 3), dtype=np.uint8)
    mask = np.zeros((80, 90), np.uint8); mask[20:60, 20:70] = 255
    protect_mask = np.zeros((80, 90), np.uint8); protect_mask[30:50, 35:55] = 255
    cv2.imwrite(str(src), image); cv2.imwrite(str(skin), mask); cv2.imwrite(str(protect), protect_mask)
    before = src.read_bytes()
    report = professional_retouch(src, out, approved_skin_mask_path=skin, protected_mask_path=protect, smoothing=0.3)
    result = cv2.imread(str(out))
    outside = (mask == 0) | (protect_mask > 0)
    assert np.array_equal(result[outside], image[outside])
    assert src.read_bytes() == before
    assert report["quality_checks"]["dimensions_preserved"]
    assert report["quality_checks"]["source_unchanged"]
    assert report["quality_checks"]["pixels_changed_outside_skin_or_inside_protection"] == 0


def test_pro_retouch_rejects_mask_dimension_mismatch(tmp_path):
    src, skin, out = [tmp_path / n for n in ("src.png", "skin.png", "out.png")]
    cv2.imwrite(str(src), np.zeros((30, 40, 3), np.uint8))
    cv2.imwrite(str(skin), np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError, match="do not match"):
        professional_retouch(src, out, approved_skin_mask_path=skin)
