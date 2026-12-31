from pathlib import Path
import tempfile
import cv2
import numpy as np
import pytest
from app.engine import inspect, retouch, read_image, device_info, _blend


def test_export_dimensions_and_source_untouched():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src, out = root / "source.png", root / "result.png"
        img = np.full((180, 240, 3), 128, dtype=np.uint8)
        img[60:120, 80:160] = (110, 140, 180)
        assert cv2.imwrite(str(src), img)
        before = src.read_bytes()
        report = retouch(src, out, exposure_ev=0.1)
        assert report["export"]["width"] == 240
        assert report["export"]["height"] == 180
        assert report["quality_checks"]["source_file_untouched"] is True
        assert src.read_bytes() == before
        assert read_image(out).shape == img.shape
        assert inspect(src)["image"]["width"] == 240


def test_no_op_preserves_pixels():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src, out = root / "source.png", root / "result.png"
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)
        assert cv2.imwrite(str(src), img)
        retouch(src, out, skin_smoothing=0, exposure_ev=0, contrast=1, warmth=0)
        assert np.array_equal(read_image(src), read_image(out))


def test_mask_dimension_mismatch_rejected():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src, mask, out = root / "source.png", root / "mask.png", root / "out.png"
        cv2.imwrite(str(src), np.zeros((40, 50, 3), np.uint8))
        cv2.imwrite(str(mask), np.zeros((20, 20), np.uint8))
        with pytest.raises(ValueError, match="do not match"):
            retouch(src, out, skin_mask_path=mask)


def test_device_info_has_expected_schema():
    info = device_info()
    assert "cuda_available" in info and "device" in info


def test_blend_keeps_original_outside_mask():
    original = np.full((20, 30, 3), 50, np.uint8)
    edited = np.full_like(original, 200)
    mask = np.zeros((20, 30), np.uint8)
    mask[:, 10:20] = 255
    blended, backend = _blend(original, edited, mask)
    assert np.all(blended[:, :10] == 50)
    assert np.all(blended[:, 20:] == 50)
    assert np.all(blended[:, 10:20] == 200)
    assert backend in {"cpu-numpy", "cuda:0"}


def test_segmentation_model_hash_is_pinned():
    from app.segmentation import MODEL_SHA256, MODEL_FILENAME, CLASS_NAMES
    assert len(MODEL_SHA256) == 64
    assert MODEL_FILENAME.endswith(".tflite")
    assert CLASS_NAMES == ("background", "hair", "body_skin", "face_skin", "clothes", "others")


def test_segmentation_model_verification_rejects_wrong_file(tmp_path):
    from app.segmentation import verify_model
    bad_model = tmp_path / "wrong.tflite"
    bad_model.write_bytes(b"not-the-official-model")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_model(bad_model)


def test_segmentation_model_verification_requires_file(tmp_path):
    from app.segmentation import verify_model
    with pytest.raises(FileNotFoundError, match="Segmentation model not found"):
        verify_model(tmp_path / "missing.tflite")


def test_protected_mask_is_excluded_from_skin_smoothing(tmp_path):
    src, out, skin, protect = (tmp_path / n for n in ("src.png", "out.png", "skin.png", "protect.png"))
    rng = np.random.default_rng(42)
    image = rng.integers(60, 190, (64, 64, 3), dtype=np.uint8)
    skin_mask = np.full((64, 64), 255, dtype=np.uint8)
    protected = np.zeros((64, 64), dtype=np.uint8)
    protected[:, :32] = 255
    cv2.imwrite(str(src), image)
    cv2.imwrite(str(skin), skin_mask)
    cv2.imwrite(str(protect), protected)
    report = retouch(src, out, skin_mask_path=skin, protected_mask_path=protect, skin_smoothing=0.2)
    assert report["mask_safety"]["protected_mask_supplied"] is True
    assert report["mask_safety"]["protected_pixels_excluded"] == 64 * 32
    assert report["mask_safety"]["skin_mask_pixels_after_protection"] == 64 * 32
    assert np.array_equal(read_image(src)[:, :32], read_image(out)[:, :32])


def test_cloud_worker_rejects_unscoped_source_key():
    from cloud.worker.handler import handler
    with pytest.raises(ValueError, match="source_key is not scoped"):
        handler({"input": {"job_id": "a" * 32, "source_key": "jobs/other/source.jpg"}})


def test_cloud_worker_rejects_invalid_job_id():
    from cloud.worker.handler import handler
    with pytest.raises(ValueError, match="Invalid job_id"):
        handler({"input": {"job_id": "../../bad", "source_key": "jobs/x/source.jpg"}})


def test_cloud_worker_default_is_safe_noop(tmp_path, monkeypatch):
    import cloud.worker.handler as worker
    from app.engine import read_image

    job_id = "a" * 32
    source_key = f"jobs/{job_id}/source.jpg"
    source_image = np.full((48, 64, 3), 127, dtype=np.uint8)
    encoded = cv2.imencode(".jpg", source_image)[1].tobytes()
    stored = {}

    class FakeStorage:
        def download(self, key, path):
            assert key == source_key
            Path(path).write_bytes(encoded)

        def put_file(self, key, path, content_type):
            stored["key"] = key
            stored["content_type"] = content_type
            stored["image"] = read_image(path)

    monkeypatch.setattr(worker, "ObjectStorage", FakeStorage)
    monkeypatch.setattr(worker, "segment_portrait", lambda image: {
        "masks": {
            "hair": np.zeros(image.shape[:2], np.uint8),
            "clothes": np.zeros(image.shape[:2], np.uint8),
            "others": np.zeros(image.shape[:2], np.uint8),
            "face_skin": np.ones(image.shape[:2], np.uint8) * 255,
            "body_skin": np.zeros(image.shape[:2], np.uint8),
            "background": np.zeros(image.shape[:2], np.uint8),
        },
        "skin_mask": np.ones(image.shape[:2], np.uint8) * 255,
    })

    result = worker.handler({"input": {
        "job_id": job_id,
        "source_key": source_key,
        "options": {"skin_smoothing": 0.0, "jpeg_quality": 96},
    }})
    assert result["retouch_applied"] is False
    assert stored["key"] == f"jobs/{job_id}/result.jpg"
    assert stored["content_type"] == "image/jpeg"
    assert stored["image"].shape == source_image.shape
    assert np.max(cv2.absdiff(stored["image"], source_image)) <= 2


def test_cloud_worker_blocks_automatic_smoothing(tmp_path, monkeypatch):
    import cloud.worker.handler as worker
    job_id = "b" * 32
    source_key = f"jobs/{job_id}/source.jpg"
    image = np.full((32, 32, 3), 120, dtype=np.uint8)
    encoded = cv2.imencode(".jpg", image)[1].tobytes()

    class FakeStorage:
        def download(self, key, path):
            Path(path).write_bytes(encoded)

        def put_file(self, *args, **kwargs):
            pytest.fail("No output should be stored when smoothing is blocked")

    monkeypatch.setattr(worker, "ObjectStorage", FakeStorage)
    monkeypatch.setattr(worker, "segment_portrait", lambda image: {
        "masks": {name: np.zeros(image.shape[:2], np.uint8) for name in
                  ("hair", "clothes", "others", "face_skin", "body_skin", "background")},
        "skin_mask": np.zeros(image.shape[:2], np.uint8),
    })
    with pytest.raises(ValueError, match="AUTOMATIC_RETOUCH_BLOCKED"):
        worker.handler({"input": {
            "job_id": job_id,
            "source_key": source_key,
            "options": {"skin_smoothing": 0.05, "jpeg_quality": 96},
        }})


def _load_cloud_key_validator(monkeypatch, tmp_path):
    import os, sys
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'cloud-tests.db'}")
    monkeypatch.setenv("RUNPOD_ENDPOINT_ID", "test-endpoint")
    monkeypatch.setenv("RUNPOD_API_KEY", "test-runpod-key")
    monkeypatch.setenv("PUBLIC_API_URL", "https://api.example.test")
    monkeypatch.setenv("API_SHARED_SECRET", "test-secret")
    sys.modules.pop("app.cloud_api", None)
    from app.cloud_api import _validated_result_key
    return _validated_result_key


def test_cloud_result_key_must_be_exactly_scoped_to_job(monkeypatch, tmp_path):
    _validated_result_key = _load_cloud_key_validator(monkeypatch, tmp_path)
    job_id = "c" * 32
    expected = f"jobs/{job_id}/result.jpg"
    assert _validated_result_key(job_id, expected) == expected
    assert _validated_result_key(job_id, f"jobs/{'d' * 32}/result.jpg") is None
    assert _validated_result_key(job_id, "../../private/secret.jpg") is None
    assert _validated_result_key(job_id, None) is None


def test_cloud_result_key_rejects_non_string_values(monkeypatch, tmp_path):
    _validated_result_key = _load_cloud_key_validator(monkeypatch, tmp_path)
    assert _validated_result_key("e" * 32, {"key": "anything"}) is None


def test_worker_dockerfile_installs_model_where_loader_expects_it():
    project = Path(__file__).resolve().parents[1]
    docker = (project / "Dockerfile.worker").read_text()
    source = (project / "app/segmentation.py").read_text()
    assert 'Path(__file__).resolve().parent.parent / "models"' in source
    assert "mkdir -p /workspace/app/models" in docker
    assert "pathlib.Path('app/models')/MODEL_FILENAME" in docker
