# Skin Retouch Studio v0.4.3 — Free Cloud Prototype

This release adds `hf_space/`, a deployable Hugging Face Spaces app. It intentionally starts with segmentation review rather than automatic retouching.

## Deploy
1. Create a new Hugging Face Space and select **Gradio**.
2. Upload the contents of `hf_space/` to the Space repository root.
3. Wait for the Space to build. The model is downloaded on first run and its SHA-256 is checked.

Choose the free CPU hardware for the initial test. Processing will be slower than a GPU. The Space uses temporary runtime storage; images are not kept as a durable library and can be lost on restart. No Supabase, Cloudflare R2, RunPod, or payment card is required for this prototype.

## Scope and honest limitations
The app accepts a portrait and produces a segmentation overlay and proposed mask only. It does not apply skin smoothing, blemish removal, dodge-and-burn, or color correction. The six-class model does not separately identify facial features or facial hair, so automatic retouching is deliberately disabled until a validated protection pipeline exists.

The Space is a temporary cloud test interface. ChatGPT-only upload-and-return integration remains a later phase and is not included here.
