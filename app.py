from __future__ import annotations
import hashlib, os, tempfile, urllib.request, uuid
from pathlib import Path
import cv2
import gradio as gr
import numpy as np
from PIL import Image

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
MODEL_SHA256 = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"
MODEL_PATH = Path("/tmp/skin-retouch-model/selfie_multiclass_256x256.tflite")
CLASS_NAMES = ("background", "hair", "body_skin", "face_skin", "clothes", "others")

def ensure_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        tmp = MODEL_PATH.with_suffix(".download")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError("Segmentation model checksum verification failed")
        tmp.replace(MODEL_PATH)
    digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        raise RuntimeError("Cached segmentation model checksum verification failed")
    return digest

def segment(pil_image: Image.Image, threshold: float):
    if pil_image is None:
        raise gr.Error("Upload a portrait first.")
    rgb = np.asarray(pil_image.convert("RGB"))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise gr.Error("Please upload a valid RGB image.")
    if max(rgb.shape[:2]) > 3000:
        scale = 3000 / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, (int(rgb.shape[1]*scale), int(rgb.shape[0]*scale)), interpolation=cv2.INTER_AREA)
    digest = ensure_model()
    import mediapipe as mp
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        output_category_mask=False, output_confidence_masks=True)
    with mp.tasks.vision.ImageSegmenter.create_from_options(options) as runner:
        result = runner.segment(mp_image)
    if not result.confidence_masks or len(result.confidence_masks) != len(CLASS_NAMES):
        raise RuntimeError("Unexpected segmentation model output")
    h, w = rgb.shape[:2]
    masks = {}
    for name, confidence_image in zip(CLASS_NAMES, result.confidence_masks):
        confidence = np.asarray(confidence_image.numpy_view(), dtype=np.float32).squeeze()
        confidence = cv2.resize(confidence, (w, h), interpolation=cv2.INTER_LINEAR)
        masks[name] = np.where(confidence >= float(threshold), 255, 0).astype(np.uint8)
    skin = cv2.max(masks["face_skin"], masks["body_skin"])
    overlay = rgb.copy()
    # Preview only: green indicates proposed skin; red indicates hair/clothes/other classes.
    green = np.zeros_like(rgb); green[:,:,1] = 255
    red = np.zeros_like(rgb); red[:,:,0] = 255
    skin_a = (skin > 0)[:,:,None]
    protected = cv2.max(cv2.max(masks['hair'], masks['clothes']), masks['others']) > 0
    overlay = np.where(skin_a, (0.55*overlay + 0.45*green).astype(np.uint8), overlay)
    overlay = np.where(protected[:,:,None], (0.65*overlay + 0.35*red).astype(np.uint8), overlay)
    out_dir = Path("/tmp/skin-retouch-studio-outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    mask_path = out_dir / f"{token}-proposed_skin_mask.png"
    preview_path = out_dir / f"{token}-segmentation_preview.png"
    cv2.imwrite(str(mask_path), skin)
    Image.fromarray(overlay).save(preview_path)
    info = (f"**Segmentation preview only — no retouch applied.**\n\n"
            f"Image analyzed: {w} × {h}px\n\n"
            f"Model: Google MediaPipe selfie multiclass 256×256 (Apache-2.0)\n\n"
            f"SHA-256 verified: `{digest}`\n\n"
            f"**Important limitations:** this model does not separately detect eyes, eyebrows, lips, beard or moustache. It can misclassify skin, especially darker skin tones. The mask must be visually checked and must not be used for automatic smoothing without a separate feature-protection stage.")
    return str(preview_path), str(mask_path), info

with gr.Blocks(title="Skin Retouch Studio — Cloud Prototype") as demo:
    gr.Markdown("# Skin Retouch Studio\n### Cloud prototype · Phase 1: portrait segmentation review")
    gr.Markdown("Upload a portrait to inspect the proposed skin segmentation. This build does **not** modify or retouch your photo. Uploaded files are processed in temporary runtime storage; this free prototype does not provide permanent storage.")
    with gr.Row():
        source = gr.Image(type="pil", label="Original portrait")
        preview = gr.Image(type="filepath", label="Segmentation preview")
    threshold = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Segmentation confidence threshold")
    run = gr.Button("Analyze portrait", variant="primary")
    mask_file = gr.File(label="Proposed skin mask (PNG)")
    report = gr.Markdown()
    run.click(segment, inputs=[source, threshold], outputs=[preview, mask_file, report])
    gr.Markdown("---\n**Safety note:** proposed skin masks are not guaranteed to protect facial features or facial hair. Do not use this output as an automatic retouch mask.")

demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
