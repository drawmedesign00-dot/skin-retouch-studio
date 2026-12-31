# Skin Retouch Studio 0.4.2 — Phase 1 + Phase 2

This release adds the first cloud-ready engine boundary and cloud job control plane to the audited v0.3.0 project. It does **not** claim that the current segmentation model is sufficient for professional automatic retouching.

## What is included

### Phase 1 — engine safety and processing boundary
- Retains the existing source-preserving, dimension-verified retouch engine.
- Adds an explicit `protected_mask_path` input. Protected pixels are removed from the skin-retouch mask before smoothing.
- Keeps segmentation class masks separate and labels the combined skin mask as review-required.
- The cloud worker fails closed if non-zero automatic smoothing is requested without a validated facial-feature/facial-hair protection model. It will not silently smooth eyes, brows, lips, beard or moustache.
- The existing MediaPipe model only classifies background, hair, body skin, face skin, clothes and others. It is not a facial-feature parser. Its inference is CPU, not GPU.

### Phase 2 — cloud processing backend
- FastAPI cloud control plane (`app/cloud_api.py`).
- PostgreSQL job records (`retouch_jobs`).
- Cloudflare R2 / S3-compatible private object storage adapter (`app/storage.py`).
- RunPod Serverless job submission and status polling. The API passes a private object key to the worker; the worker downloads through its own R2 credentials (no signed source URL is exposed in the job payload).
- Isolated worker handler (`cloud/worker/handler.py`) and worker container (`Dockerfile.worker`).
- API container (`Dockerfile.api`).
- Upload validation, 30 MB request cap, 50 MP pixel cap, private object keys, short-lived signed download links, and a sample 1-day R2 lifecycle rule.

## API contract (cloud backend only; not ChatGPT integration)

- `GET /health`
- `POST /v1/jobs` — multipart `image`, optional `options_json` form field.
- `GET /v1/jobs/{job_id}` — returns `queued`, `running`, `completed` or `failed`; completed jobs include a signed result URL valid for 5 minutes.

Every route except health requires `X-API-Key` matching `API_SHARED_SECRET`. Disable public interactive API docs in production (they are disabled here).

Example `options_json`:

```json
{"skin_smoothing":0.0,"jpeg_quality":96}
```

Non-zero smoothing is deliberately blocked in the worker until facial-feature and facial-hair protection is validated. This is a safety gate, not a completed retouch-quality claim.

## Deployment layout

1. Build and deploy `Dockerfile.api` as a small CPU web service. Configure `.env.cloud.example` values in the provider's secret manager; never commit real credentials.
2. Create a private Cloudflare R2 bucket and configure `deploy/r2-lifecycle.json` (one-day expiration is a conservative starting point; adjust only after deciding the retention policy).
3. Create PostgreSQL database and set `DATABASE_URL`.
4. Build `Dockerfile.worker` and deploy it as a RunPod Serverless endpoint. Configure the same R2 credentials in the worker environment. The current segmentation model is downloaded at image build and SHA-256 checked.
5. Set `RUNPOD_ENDPOINT_ID`, `RUNPOD_API_KEY`, `PUBLIC_API_URL`, and `API_SHARED_SECRET` on the API service.
6. Configure TLS, provider-level request limits, monitoring, backups and secret rotation before accepting real portraits.

## Important limitations / release gates

- This is a deployable integration scaffold, not a cloud deployment: no cloud account, credentials, database, bucket or RunPod endpoint was available to provision or exercise here.
- The worker currently performs a safe no-op export by default. Automatic retouch is blocked for non-zero smoothing until a commercially usable facial parsing / facial-hair protection model is integrated and visually validated.
- The MediaPipe segmentation model runs on CPU. This build does not claim that the whole pipeline uses a cloud GPU.
- No visual quality/fairness benchmark has been run on representative portrait images. Do not use as a finished commercial retouch service yet.
- Add database migrations (Alembic), structured logs, metrics/alerts, rate limiting, user-level quotas, abuse controls, deletion workflow and provider-specific security review before production.
- RunPod job polling is synchronous per status request. A production deployment should add a background reconciler and bounded provider retry/backoff.
- The worker Docker build now stores the verified model at the exact path used by the segmentation loader. RunPod status API outages return a retryable 502 without incorrectly failing the job. Result object keys are checked against the exact job-scoped output path before a signed URL can be issued. Failed queue submissions trigger best-effort source-object cleanup.
- Keep source images private. Signed URLs expire quickly; never log them.

## Why the worker blocks automatic smoothing

The existing Google MediaPipe multiclass model has no distinct labels for eyes, eyebrows, lips, beard or moustache. Applying its face-skin mask directly can damage those features. The new protected-mask parameter creates the engine contract needed for a validated face parser, but a protection mask must come from a suitable model and pass image-level QA before smoothing can be enabled.
