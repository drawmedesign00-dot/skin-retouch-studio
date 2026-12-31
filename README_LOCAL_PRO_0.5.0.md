# Skin Retouch Studio v0.5.0 — Local Pro Engine

This is a Windows-local, non-generative portrait retouch workflow. It uses the existing pinned MediaPipe multiclass segmentation model to propose skin regions, then requires mask review before retouching. It does **not** claim one-click professional results or automatic facial-feature protection.

## Target PC
Windows 11, Python 3.11, NVIDIA RTX 3060 12GB, 32GB RAM. The v0.5 pipeline is CPU-based for segmentation/filtering. The RTX is detected if CUDA PyTorch is already installed, but this version does not yet accelerate these OpenCV operations on CUDA.

## Install (one time)
Open PowerShell in this folder:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\install_windows.ps1
```

## Step 1 — Generate review masks

```powershell
.\.venv\Scripts\python.exe scripts\pro_retouch.py "C:\path\portrait.jpg" --propose
```

Review `workspace\portrait\skin_preview.jpg` at 100–200%. Edit `skin_proposal.png` to remove eyes, brows, lips, teeth, beard/moustache, hair and any non-skin pixels. White = allowed skin area. Create a separate `protect.png` if needed (white = never edit).

## Step 2 — Retouch with approved masks

```powershell
.\.venv\Scripts\python.exe scripts\pro_retouch.py "C:\path\portrait.jpg" --skin-mask "workspace\portrait\skin_proposal.png" --protect-mask "C:\path\protect.png" --output "C:\path\retouched.png" --smoothing 0.18 --texture 1.0
```

Optional blemish mask: white marks the blemishes to remove. Inpainting is clipped to the approved skin mask.

## Controls
- `--smoothing`: 0–0.45. Start at 0.10–0.20; avoid high values.
- `--texture`: 0.5–1.25. 1.0 retains the original high-frequency layer.
- `--threshold`: 0.05–0.95 segmentation confidence threshold; default 0.55.

## Important limitations
- MediaPipe classes are background, hair, body skin, face skin, clothes and others. It does not separately parse eyes, eyebrows, lips, teeth, beard or moustache. Manual review/protection is mandatory.
- Segmentation inference and OpenCV retouch operations run on CPU in this version. RTX 3060 is detected but is not yet used to accelerate these operations.
- This is a controlled retouch engine foundation, not a replacement for expert manual Photoshop retouching. Always inspect results at 100–200% and compare against the original.
- Original source is read-only; output dimensions are preserved. Use PNG for a lossless export.

## Privacy
Processing is local. Uploaded portraits are not sent to a cloud service by these scripts. The segmentation model is downloaded once from Google's MediaPipe model host during installation; the model file hash is checked.
