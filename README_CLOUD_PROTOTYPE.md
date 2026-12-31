---
title: Skin Retouch Studio Cloud Prototype
emoji: ­ƒû╝´©Å
colorFrom: blue
colorTo: cyan
sdk: gradio
sdk_version: 6.5.1
app_file: app.py
pinned: false
---

# Skin Retouch Studio ÔÇö Free Cloud Prototype

This Hugging Face Space is an early cloud-hosted segmentation review prototype. It downloads the upstream Google MediaPipe segmentation model at runtime and verifies its SHA-256 before inference.

## Current scope
- Upload a portrait and inspect a proposed skin segmentation overlay.
- Export the proposed skin mask as PNG.
- No automatic skin retouching is enabled in this build.
- No persistent image storage or job database. Runtime files are temporary and may be discarded when the Space restarts.

## Known model limitations
The six-class model does not independently classify eyes, eyebrows, lips, beard or moustache. Its output is not a safe final retouch mask and must not be used for automatic smoothing without a separate facial-feature protection stage. Performance is not uniform across all skin tones.

Model: Google MediaPipe selfie multiclass 256x256, Apache-2.0. Model URL and expected SHA-256 are pinned in `app.py`.
