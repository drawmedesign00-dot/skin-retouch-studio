# Skin Retouch Studio v0.4.1

## Phase 1 + Phase 2 maintenance update

- Fixed a syntax error in the cloud API upload cleanup block that prevented the API module from compiling.
- Changed the RunPod handoff to pass a job-scoped private R2 object key instead of a pre-signed source URL.
- Updated the worker to fetch source objects using its own configured R2 credentials.
- Added strict job ID and source-key scope validation in the worker to prevent cross-job object access.
- Added worker-side validation for retouch options, source file size and decoded image dimensions.
- Kept automatic skin smoothing fail-closed until a validated facial-feature and facial-hair protection model is available.
- Added worker tests for job-scope validation, safe no-op output and automatic-smoothing rejection.

## Verification

- `python -m compileall -q app cloud tests` — passed.
- `pytest -q` — 13 passed.
- No live Cloudflare R2, PostgreSQL or RunPod credentials were available; cloud-provider integration is not represented as live-tested.
