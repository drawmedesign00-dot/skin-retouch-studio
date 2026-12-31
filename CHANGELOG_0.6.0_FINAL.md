# 0.6.0
- Added a local Gradio studio UI with automatic mask proposal, skin/protection mask editors, conservative controls and PNG export.
- Added MediaPipe FaceMesh-derived protection proposals for eyes, brows, lips and nostril details.
- Added AVIF input decoding.
- Added Windows installer CUDA 12.8 PyTorch installation and post-install GPU report.
- Changed CUDA frequency refinement to tiled processing to reduce peak VRAM use on large portraits.
- Added explicit accuracy and facial-hair limitations; no unsupported 90% guarantee.
