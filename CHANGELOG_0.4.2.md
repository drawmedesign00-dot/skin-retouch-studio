# Skin Retouch Studio v0.4.2

## Phase 1 + Phase 2 cloud reliability fixes

- Fixed a critical worker-image path mismatch: the verified MediaPipe model is now installed under `/workspace/app/models`, matching the segmentation loader's default model path. Previously, a freshly built worker image would download the model but fail to find it at inference time.
- Hardened RunPod polling: transient provider API/network errors now return a retryable 502 and do not mark the user's job as failed.
- Reject unknown RunPod status values rather than silently treating them as active jobs.
- Validate the worker's result object key against the exact `jobs/{job_id}/result.jpg` path before issuing a signed download URL.
- Detect and fail closed on completed database jobs that have no result object reference.
- Perform best-effort deletion of the uploaded source object when RunPod submission fails.
- Added regression tests for result-key scoping and invalid result references.

## Verification

- `python -m compileall -q app cloud tests` — passed.
- `pytest -q` — 16 passed.
- No live Cloudflare R2, PostgreSQL or RunPod credentials were available; provider deployment and live integration remain untested.
- Automatic skin smoothing remains disabled pending a validated, commercially usable facial-feature and facial-hair protection model.
