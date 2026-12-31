# Skin Retouch Studio 0.6.0 — Local Desktop Workflow

Windows 11 · Python 3.11 · NVIDIA RTX 3060 12 GB target · local-only processing.

## Install once

Open PowerShell in the extracted project folder and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\install_windows.ps1
```

The installer creates `.venv`, installs the app and AVIF decoder, installs CUDA 12.8 PyTorch wheels, downloads the official MediaPipe multiclass segmentation model, and verifies its SHA-256. A compatible NVIDIA driver is required for CUDA; if CUDA is unavailable, the application reports CPU fallback.

## Start the app

```powershell
.\scripts\start_studio.ps1
```

The local UI opens at `http://127.0.0.1:7860`. It does not create a public share link and does not upload portraits to a cloud service.

## Workflow

1. Choose a JPG, PNG or AVIF portrait.
2. Generate automatic masks.
3. Review the green skin candidate and red protected facial features.
4. In the **Skin mask** editor, white means eligible for retouch; black means do not retouch. Use the eraser to remove unsafe areas. Explicitly exclude beard/moustache, teeth, glasses, jewelry and uncertain edges.
5. In the **Protection mask** editor, white means never retouch. Add any extra protected regions.
6. Set conservative smoothing and texture retention, then apply retouch.
7. Download the full-resolution PNG. The source image is never overwritten.

## What the model does and does not do

- Google MediaPipe multiclass segmentation proposes face/body skin and excludes hair, clothes, background and other classes.
- MediaPipe FaceMesh automatically proposes protection for eyes, eyebrows, lips and nostril detail when a face is detected.
- The segmentation model does not label beard/moustache, teeth, glasses, jewelry or every edge independently. Those areas must be reviewed in the built-in mask editor. The app does not claim a measured 90% accuracy score; that requires a representative, manually annotated benchmark across skin tones, ages, facial hair, poses and lighting.
- Retouching is non-generative and mask-clipped. It does not synthesize new facial detail. Original dimensions are preserved and PNG is lossless.
- CUDA accelerates the frequency refinement stage when CUDA PyTorch is detected. MediaPipe segmentation and OpenCV blemish inpainting remain CPU operations.

## Safety and privacy

- Retouching is blocked until masks have been generated and supplied through the UI.
- The protection mask is subtracted from the skin mask again immediately before processing.
- Output is saved separately under `workspace/studio/`.
- Local server binds only to `127.0.0.1`; no public sharing is enabled.

## Troubleshooting

- If CUDA is unavailable, update the NVIDIA driver and rerun the installer. The app still works in CPU mode.
- If the MediaPipe model is missing or its hash fails, rerun `scripts/download_segmentation_model.ps1`.
- If AVIF cannot be opened, rerun the installer to install `pillow-avif-plugin`.
