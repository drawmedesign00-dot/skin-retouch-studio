# v0.4.3 — Free Cloud Prototype

- Added a Hugging Face Spaces Gradio app for cloud portrait segmentation review.
- Added runtime download and SHA-256 verification for the Google MediaPipe model.
- Added temporary in-memory/runtime workflow; no external object storage, database, RunPod, or payment card required for initial deployment.
- Explicitly disabled automatic retouching: the upstream model does not protect eyes, brows, lips, beard, or moustache as separate classes.
- This is a prototype, not the final ChatGPT-only interface and not a production retouch engine.
