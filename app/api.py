from __future__ import annotations

import os
import secrets
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from app.engine import inspect, create_skin_mask, retouch, write_image, device_info, read_image
from app.segmentation import segment_portrait, model_path, MODEL_SHA256, verify_model

app = FastAPI(title="Skin Retouch Studio Local Engine", version="0.3.0", docs_url="/docs")
API_KEY = os.environ.get("SKIN_RETOUCH_API_KEY", "")
DATA_DIR = Path(os.environ.get("SKIN_RETOUCH_DATA", str(Path.home() / "SkinRetouchStudio"))).resolve()
IN_DIR, OUT_DIR = DATA_DIR / "inputs", DATA_DIR / "outputs"
IN_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD = 50 * 1024 * 1024


def authorize(x_api_key: str | None) -> None:
    if not API_KEY or not secrets.compare_digest(x_api_key or "", API_KEY):
        raise HTTPException(401, "Set SKIN_RETOUCH_API_KEY and provide X-API-Key")


async def save_upload(upload: UploadFile, destination: Path) -> Path:
    if upload.content_type not in {"image/jpeg", "image/png", "application/octet-stream"}:
        raise HTTPException(415, "Only PNG and JPEG uploads are supported")
    data = await upload.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Upload exceeds 50 MB")
    if not data:
        raise HTTPException(400, "Empty upload")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid image")
        destination.write_bytes(data)
    except Exception:
        destination.unlink(missing_ok=True)
        raise HTTPException(400, "Invalid image file")
    return destination


@app.get("/health")
def health():
    gpu = device_info()
    try:
        model_status = verify_model(model_path())
        segmentation_model_ready = bool(model_status["verified"])
    except (FileNotFoundError, ValueError):
        segmentation_model_ready = False
    return {
        "status": "ok", "engine": "Skin Retouch Studio", "version": "0.3.0",
        **gpu,
        "segmentation_model_ready": segmentation_model_ready,
        "segmentation_model_sha256": MODEL_SHA256,
        "processing": {
            "cuda_tensor_blending_and_tone": gpu["cuda_available"],
            "opencv_detection_blur_inpainting": "CPU",
            "semantic_face_parsing": "MediaPipe multiclass model available when model weights are installed",
        },
    }


@app.post("/inspect")
async def inspect_endpoint(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)):
    authorize(x_api_key)
    suffix = Path(image.filename or "image.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}: suffix = ".jpg"
    p = await save_upload(image, IN_DIR / f"inspect_{secrets.token_hex(8)}{suffix}")
    return inspect(p)


@app.post("/skin-mask")
async def skin_mask_endpoint(image: UploadFile = File(...), x_api_key: str | None = Header(default=None)):
    authorize(x_api_key)
    suffix = Path(image.filename or "image.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}: suffix = ".jpg"
    p = await save_upload(image, IN_DIR / f"mask_{secrets.token_hex(8)}{suffix}")
    mask = create_skin_mask(p)
    out = OUT_DIR / f"skin-mask-{secrets.token_hex(8)}.png"
    write_image(out, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    return FileResponse(out, media_type="image/png", filename=out.name)


@app.post("/retouch")
async def retouch_endpoint(
    image: UploadFile = File(...),
    skin_mask: UploadFile | None = File(default=None),
    blemish_mask: UploadFile | None = File(default=None),
    dodge_mask: UploadFile | None = File(default=None),
    burn_mask: UploadFile | None = File(default=None),
    skin_smoothing: float = Form(0.12), exposure_ev: float = Form(0.0),
    contrast: float = Form(1.0), warmth: float = Form(0.0),
    x_api_key: str | None = Header(default=None),
):
    authorize(x_api_key)
    token = secrets.token_hex(8)
    suffix = Path(image.filename or "portrait.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}: suffix = ".png"
    src = await save_upload(image, IN_DIR / f"source_{token}{suffix}")
    masks = {}
    for key, upload in [("skin_mask_path", skin_mask), ("blemish_mask_path", blemish_mask), ("dodge_mask_path", dodge_mask), ("burn_mask_path", burn_mask)]:
        if upload is not None:
            masks[key] = await save_upload(upload, IN_DIR / f"{key}_{token}.png")
    out = OUT_DIR / f"retouched_{token}{suffix}"
    report = retouch(src, out, **masks, skin_smoothing=skin_smoothing, exposure_ev=exposure_ev, contrast=contrast, warmth=warmth)
    return {"report": report, "download_url": f"/download/{out.name}"}


@app.get("/download/{filename}")
def download(filename: str, x_api_key: str | None = Header(default=None)):
    authorize(x_api_key)
    if Path(filename).name != filename:
        raise HTTPException(400, "Invalid filename")
    p = OUT_DIR / filename
    if not p.is_file(): raise HTTPException(404, "Output not found")
    return FileResponse(p, filename=p.name)


@app.post("/segment")
async def segment_endpoint(
    image: UploadFile = File(...),
    threshold: float = Form(0.50),
    x_api_key: str | None = Header(default=None),
):
    """Return reviewed-needed AI class masks as a ZIP archive."""
    authorize(x_api_key)
    token = secrets.token_hex(8)
    suffix = Path(image.filename or "portrait.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png"}:
        suffix = ".jpg"
    src = await save_upload(image, IN_DIR / f"segment_{token}{suffix}")
    source = read_image(src)
    try:
        result = segment_portrait(source, threshold=threshold)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(500, str(exc))

    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, mask in result["masks"].items():
            ok, encoded = cv2.imencode(".png", mask)
            if ok:
                bundle.writestr(f"{name}.png", encoded.tobytes())
        ok, encoded = cv2.imencode(".png", result["skin_mask"])
        if ok:
            bundle.writestr("skin_combined_review_required.png", encoded.tobytes())
        overlay = source.copy()
        tint = np.zeros_like(source)
        tint[:, :, 1] = result["skin_mask"]
        overlay = cv2.addWeighted(overlay, 0.72, tint, 0.28, 0)
        ok, encoded = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            bundle.writestr("skin_mask_overlay_preview.jpg", encoded.tobytes())
        bundle.writestr("metadata.json", __import__("json").dumps(result["metadata"], indent=2))
    archive.seek(0)
    return StreamingResponse(
        archive,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="segmentation-{token}.zip"'},
    )
