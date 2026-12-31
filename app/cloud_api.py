from __future__ import annotations

import os
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import DateTime, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from app.storage import ObjectStorage

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(30 * 1024 * 1024)))
DATABASE_URL = os.environ["DATABASE_URL"]
RUNPOD_ENDPOINT_ID = os.environ["RUNPOD_ENDPOINT_ID"]
RUNPOD_API_KEY = os.environ["RUNPOD_API_KEY"]
PUBLIC_API_URL = os.environ["PUBLIC_API_URL"].rstrip("/")
API_SHARED_SECRET = os.environ["API_SHARED_SECRET"]

engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=5)
Session = sessionmaker(bind=engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "retouch_jobs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued", index=True)
    source_key: Mapped[str] = mapped_column(String(512), nullable=False)
    result_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    runpod_job_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


Base.metadata.create_all(engine)
app = FastAPI(title="Skin Retouch Studio Cloud API", version="0.4.2", docs_url=None, redoc_url=None)


def _auth(value: str | None) -> None:
    if not value or not secrets.compare_digest(value, API_SHARED_SECRET):
        raise HTTPException(401, "Unauthorized")


def _validated_result_key(job_id: str, candidate: Any) -> str | None:
    """Accept only the one output object path assigned to this job."""
    expected = f"jobs/{job_id}/result.jpg"
    return expected if isinstance(candidate, str) and secrets.compare_digest(candidate, expected) else None


class RetouchOptions(BaseModel):
    # Conservative default. Full facial-feature parsing is a release gate, not assumed.
    skin_smoothing: float = Field(default=0.0, ge=0.0, le=0.12)
    jpeg_quality: int = Field(default=96, ge=90, le=100)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "skin-retouch-studio-cloud", "version": "0.4.1"}


@app.post("/v1/jobs", status_code=202)
async def submit_job(
    image: UploadFile = File(...),
    options_json: str = Form('{"skin_smoothing":0.0,"jpeg_quality":96}'),
    x_api_key: str | None = Header(default=None),
) -> dict[str, Any]:
    _auth(x_api_key)
    if image.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(415, "Upload a JPEG or PNG image")
    data = await image.read(MAX_UPLOAD_BYTES + 1)
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413 if data else 400, "Image is empty or exceeds upload limit")
    import cv2
    import numpy as np
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.ndim not in (2, 3):
        raise HTTPException(400, "Invalid image")
    if decoded.shape[0] * decoded.shape[1] > 50_000_000:
        raise HTTPException(413, "Image dimensions exceed the 50-megapixel limit")
    try:
        options = RetouchOptions.model_validate_json(options_json)
    except Exception as exc:
        raise HTTPException(422, "Invalid retouch options") from exc

    job_id = secrets.token_hex(16)
    source_key = f"jobs/{job_id}/source.{ 'png' if image.content_type == 'image/png' else 'jpg' }"
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(data)
        temp_path = tmp.name
    try:
        storage = ObjectStorage()
        storage.put_file(source_key, temp_path, image.content_type)
    except Exception as exc:
        raise HTTPException(502, "Could not store source image") from exc
    finally:
        Path(temp_path).unlink(missing_ok=True)

    with Session() as db:
        job = Job(id=job_id, status="submitting", source_key=source_key)
        db.add(job)
        db.commit()
    payload = {"input": {
        "job_id": job_id,
        "source_key": source_key,
        "options": options.model_dump(),
    }}
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/run",
                headers={"Authorization": f"Bearer {RUNPOD_API_KEY}"}, json=payload,
            )
            response.raise_for_status()
            provider_id = response.json()["id"]
        with Session() as db:
            job = db.get(Job, job_id)
            job.runpod_job_id = provider_id
            job.status = "queued"
            job.updated_at = datetime.now(timezone.utc)
            db.commit()
    except Exception as exc:
        with Session() as db:
            job = db.get(Job, job_id)
            if job is not None:
                job.status = "failed"
                job.error_code = "WORKER_SUBMISSION_FAILED"
                job.updated_at = datetime.now(timezone.utc)
                db.commit()
        # A failed queue submission should not leave the customer's portrait in
        # object storage indefinitely. Cleanup is best-effort; lifecycle expiry
        # remains the backstop if the storage provider is temporarily unavailable.
        try:
            ObjectStorage().delete(source_key)
        except Exception:
            pass
        raise HTTPException(502, "Could not submit processing job") from exc
    return {"job_id": job_id, "status": "queued", "status_url": f"{PUBLIC_API_URL}/v1/jobs/{job_id}"}


@app.get("/v1/jobs/{job_id}")
async def get_job(job_id: str, x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(x_api_key)
    with Session() as db:
        job = db.get(Job, job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        snapshot = {"id": job.id, "status": job.status, "provider_id": job.runpod_job_id,
                    "result_key": job.result_key, "error_code": job.error_code}
    if snapshot["status"] in {"queued", "submitting", "running"} and snapshot["provider_id"]:
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.get(
                    f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/status/{snapshot['provider_id']}",
                    headers={"Authorization": f"Bearer {RUNPOD_API_KEY}"},
                )
                response.raise_for_status()
                provider = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            # Do not mark a job failed because the provider status API is
            # temporarily unavailable. The client can safely poll again.
            raise HTTPException(502, "Processing status is temporarily unavailable") from exc
        provider_status = provider.get("status", "IN_QUEUE")
        status_map = {"IN_QUEUE": "queued", "IN_PROGRESS": "running", "COMPLETED": "completed", "FAILED": "failed", "CANCELLED": "failed", "TIMED_OUT": "failed"}
        new_status = status_map.get(provider_status)
        output = provider.get("output") or {}
        with Session() as db:
            job = db.get(Job, job_id)
            if job is None:
                raise HTTPException(404, "Job not found")
            if new_status is None:
                # Unknown provider states must never be exposed as successful
                # or silently converted into a valid state. Keep polling safe.
                raise HTTPException(502, "RunPod returned an unrecognized job status")
            job.status = new_status
            if new_status == "completed":
                returned_result_key = output.get("result_key") if isinstance(output, dict) else None
                validated_key = _validated_result_key(job_id, returned_result_key)
                if validated_key is None:
                    job.status = "failed"
                    job.error_code = "INVALID_RESULT_REFERENCE"
                else:
                    job.result_key = validated_key
            elif new_status == "failed":
                job.error_code = "PROCESSING_FAILED"
            job.updated_at = datetime.now(timezone.utc)
            db.commit()
        snapshot.update(status=job.status, result_key=job.result_key, error_code=job.error_code)
    if snapshot["status"] == "completed" and not snapshot["result_key"]:
        with Session() as db:
            job = db.get(Job, job_id)
            if job is not None:
                job.status = "failed"
                job.error_code = "MISSING_RESULT"
                job.updated_at = datetime.now(timezone.utc)
                db.commit()
        snapshot.update(status="failed", error_code="MISSING_RESULT")

    result: dict[str, Any] = {"job_id": job_id, "status": snapshot["status"]}
    if snapshot["status"] == "completed" and snapshot["result_key"]:
        result["result_url"] = ObjectStorage().signed_get(snapshot["result_key"], 300)
        result["result_expires_in_seconds"] = 300
    if snapshot["status"] == "failed":
        result["error_code"] = snapshot["error_code"] or "PROCESSING_FAILED"
    return result
