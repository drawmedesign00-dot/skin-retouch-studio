import numpy as np
import pytest

from app.auto_masks import facial_feature_protection


def test_feature_protection_fails_closed_without_mediapipe(monkeypatch):
    import builtins
    original = builtins.__import__
    def blocked(name, *args, **kwargs):
        if name == "mediapipe":
            raise ImportError("test missing mediapipe")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", blocked)
    mask, report = facial_feature_protection(np.zeros((100, 120, 3), np.uint8))
    assert mask.shape == (100, 120)
    assert np.count_nonzero(mask) == 0
    assert report["available"] is False


def test_tiled_frequency_path_returns_same_shape_on_cpu_simulation(monkeypatch):
    torch = pytest.importorskip("torch")
    import app.pro_pipeline as pipeline
    real_device = torch.device
    monkeypatch.setattr(torch, "device", lambda *_: real_device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    image = np.random.default_rng(7).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    alpha = np.full((96, 128, 1), 0.15, dtype=np.float32)
    output, backend = pipeline._frequency_refine_gpu(image, 0.12, 1.0, alpha)
    assert output.shape == image.shape
    assert output.dtype == np.uint8
    assert backend == "cuda:0 (tiled)"
