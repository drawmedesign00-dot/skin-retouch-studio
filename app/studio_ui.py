from __future__ import annotations
import json, hashlib, uuid
from pathlib import Path
import cv2
import gradio as gr
import numpy as np
from PIL import Image
from app.engine import read_image, device_info
from app.pro_pipeline import propose_masks, professional_retouch

WORK = Path(__file__).resolve().parent.parent / "workspace" / "studio"
WORK.mkdir(parents=True, exist_ok=True)


def _editor_value(mask: np.ndarray):
    rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    return {"background": rgb, "layers": [], "composite": rgb}


def _mask_from_editor(value, shape):
    if value is None:
        raise gr.Error("Generate masks first.")
    if isinstance(value, dict):
        arr = value.get("composite")
    else:
        arr = value
    if arr is None:
        raise gr.Error("Mask editor is empty.")
    if isinstance(arr, Image.Image):
        arr = np.array(arr)
    arr = np.asarray(arr)
    if arr.ndim == 3:
        # ImageEditor uses RGB; grayscale mask remains equal-channel.
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    if arr.shape[:2] != shape:
        arr = cv2.resize(arr.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.where(arr >= 128, 255, 0).astype(np.uint8)


def inspect_device():
    info = device_info()
    if info.get("cuda_available"):
        return f"CUDA ready — {info.get('gpu')} · {info.get('vram_gb')} GB VRAM"
    return "CPU mode — CUDA PyTorch is not installed or the NVIDIA driver is unavailable."


def generate_masks(file):
    if not file:
        raise gr.Error("Choose a portrait first.")
    path = file if isinstance(file, str) else file.name
    image = read_image(path)
    result = propose_masks(path)
    skin = result["skin_proposal"]
    protect = result["protect_proposal"]
    preview = cv2.cvtColor(result["preview"], cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    # A face parser is not a beard classifier; flag the lower-face region for review.
    report = result["metadata"]
    report["image_size"] = f"{w} × {h}"
    report["review_required"] = True
    report["retouch_allowed_automatically"] = False
    report["guidance"] = "In Skin mask: white = retouch, black = protect. Paint beard/moustache, teeth, glasses, jewelry and any non-skin area BLACK. In Protect mask: white = never retouch. Check the jawline and neck."
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return preview, _editor_value(skin), _editor_value(protect), json.dumps(report, indent=2), digest


def run_retouch(file, skin_value, protect_value, smoothing, texture, approved_source_hash):
    if not file:
        raise gr.Error("Choose a portrait first.")
    path = file if isinstance(file, str) else file.name
    current_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if not approved_source_hash or current_hash != approved_source_hash:
        raise gr.Error("The photo changed after mask generation. Generate masks again for this exact image before retouching.")
    image = read_image(path)
    h, w = image.shape[:2]
    skin = _mask_from_editor(skin_value, (h, w))
    protect = _mask_from_editor(protect_value, (h, w))
    skin[protect > 0] = 0
    if np.count_nonzero(skin) < max(100, int(h * w * 0.002)):
        raise gr.Error("Approved skin mask is too small. Check the mask editor.")
    skin_path = WORK / "approved_skin.png"
    protect_path = WORK / "protect.png"
    cv2.imwrite(str(skin_path), skin)
    cv2.imwrite(str(protect_path), protect)
    out_path = WORK / f"retouched_{Path(path).stem}_{uuid.uuid4().hex[:8]}.png"
    report = professional_retouch(path, out_path, approved_skin_mask_path=skin_path,
                                  protected_mask_path=protect_path,
                                  smoothing=float(smoothing), texture=float(texture))
    output = cv2.cvtColor(read_image(out_path), cv2.COLOR_BGR2RGB)
    return output, str(out_path), json.dumps(report, indent=2)


with gr.Blocks(title="Skin Retouch Studio") as demo:
    gr.HTML("<div id='hero'><h1>Skin Retouch Studio</h1><p>Local portrait retouch · face-aware mask proposal · protected-feature workflow</p></div>")
    gr.Markdown("**Privacy:** portraits are processed on this PC. No cloud upload. Original files are never overwritten.")
    device = gr.Markdown(inspect_device())
    with gr.Row():
        source = gr.File(label="1 · Choose portrait (JPG / PNG / AVIF)", file_types=["image"], type="filepath")
        preview = gr.Image(label="Automatic mask preview · Green = candidate skin / Red = protected facial features", type="numpy", interactive=False)
    generate = gr.Button("2 · Generate smart masks", variant="primary")
    approved_source_hash = gr.State(value=None)
    with gr.Row():
        skin_editor = gr.ImageEditor(label="3 · Skin mask — WHITE = retouch / BLACK = protect", type="numpy",
                                     image_mode="RGB", brush=gr.Brush(default_size=18, colors=["#ffffff"], default_color="#ffffff", color_mode="fixed"),
                                     eraser=gr.Eraser(default_size=24), layers=False, height=560)
        protect_editor = gr.ImageEditor(label="4 · Protection mask — WHITE = never retouch", type="numpy",
                                        image_mode="RGB", brush=gr.Brush(default_size=18, colors=["#ffffff"], default_color="#ffffff", color_mode="fixed"),
                                        eraser=gr.Eraser(default_size=24), layers=False, height=560)
    report = gr.Code(label="Detection and safety report", language="json", interactive=False)
    gr.Markdown("**Important:** automatic protection covers eyes, brows, lips and nostril details when facial landmarks are detected. Beard/moustache and uncertain edges must be checked in the mask editor. The software does not claim a measured 90% accuracy without a representative benchmark.")
    with gr.Row():
        smoothing = gr.Slider(0, 0.30, value=0.12, step=0.01, label="Skin smoothing (start low)")
        texture = gr.Slider(0.75, 1.15, value=1.0, step=0.01, label="Texture retention")
    run = gr.Button("5 · Apply retouch and export PNG", variant="primary")
    result = gr.Image(label="Retouched result", type="numpy")
    download = gr.File(label="Download full-resolution PNG")
    output_report = gr.Code(label="Retouch report", language="json", interactive=False)
    generate.click(generate_masks, inputs=[source], outputs=[preview, skin_editor, protect_editor, report, approved_source_hash])
    run.click(run_retouch, inputs=[source, skin_editor, protect_editor, smoothing, texture, approved_source_hash],
              outputs=[result, download, output_report])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, share=False,
                theme=gr.themes.Soft(), css="""
.gradio-container {max-width: 1450px !important}
#hero {padding:18px 22px;border-radius:16px;background:linear-gradient(120deg,#101827,#173b4b);color:white}
""")
