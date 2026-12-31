"""Optional stdio MCP bridge. Restricts file access to SKIN_RETOUCH_WORKSPACE."""
from pathlib import Path
import os
import cv2
from mcp.server.fastmcp import FastMCP
from app.engine import inspect, create_skin_mask, retouch, write_image, device_info
from app.segmentation import segment_portrait

ROOT = Path(os.environ.get("SKIN_RETOUCH_WORKSPACE", str(Path.home() / "SkinRetouchStudio"))).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
MCP = FastMCP("skin-retouch-studio-local")


def safe_path(value: str) -> Path:
    p = Path(value).expanduser().resolve()
    if p != ROOT and ROOT not in p.parents:
        raise ValueError(f"Path must be inside configured workspace: {ROOT}")
    return p


@MCP.tool()
def engine_status() -> dict:
    """Report local engine and CUDA availability."""
    return device_info()


@MCP.tool()
def inspect_portrait(image_path: str) -> dict:
    """Inspect a PNG/JPEG portrait; reports approximate face boxes and image metrics."""
    return inspect(safe_path(image_path))


@MCP.tool()
def generate_review_skin_mask(image_path: str, output_mask_path: str) -> dict:
    """Generate a heuristic face-skin proposal mask. Human review is mandatory."""
    src, dst = safe_path(image_path), safe_path(output_mask_path)
    mask = create_skin_mask(src)
    result = write_image(dst, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    return {**result, "warning": "Heuristic mask only; review and correct it manually before retouching."}


@MCP.tool()
def retouch_portrait(image_path: str, output_path: str, skin_mask_path: str = "", blemish_mask_path: str = "", dodge_mask_path: str = "", burn_mask_path: str = "", skin_smoothing: float = 0.12, exposure_ev: float = 0.0, contrast: float = 1.0, warmth: float = 0.0) -> dict:
    """Apply restrained non-generative retouching. Optional masks must be inside workspace."""
    kwargs = {}
    for key, value in [("skin_mask_path", skin_mask_path), ("blemish_mask_path", blemish_mask_path), ("dodge_mask_path", dodge_mask_path), ("burn_mask_path", burn_mask_path)]:
        if value: kwargs[key] = safe_path(value)
    return retouch(safe_path(image_path), safe_path(output_path), **kwargs, skin_smoothing=skin_smoothing, exposure_ev=exposure_ev, contrast=contrast, warmth=warmth)


if __name__ == "__main__":
    MCP.run(transport="stdio")


@MCP.tool()
def generate_ai_segmentation_masks(image_path: str, output_directory: str, threshold: float = 0.50) -> dict:
    """Generate MediaPipe multiclass masks. All masks require human review before retouching."""
    src = safe_path(image_path)
    out_dir = safe_path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read source image")
    result = segment_portrait(image, threshold=threshold)
    written = {}
    for name, mask in result["masks"].items():
        target = out_dir / f"{name}.png"
        written[name] = write_image(target, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    skin_path = out_dir / "skin_combined_review_required.png"
    written["skin_combined"] = write_image(skin_path, cv2.cvtColor(result["skin_mask"], cv2.COLOR_GRAY2BGR))
    return {"files": written, "metadata": result["metadata"], "warning": "Eyes, eyebrows, lips, beard and moustache are not separate classes. Inspect and manually protect these areas before retouching."}
