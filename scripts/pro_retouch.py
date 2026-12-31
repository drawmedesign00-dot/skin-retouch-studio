from __future__ import annotations
import argparse, json
from pathlib import Path
import cv2
from app.pro_pipeline import propose_masks, professional_retouch

p = argparse.ArgumentParser(description="Skin Retouch Studio local professional mask workflow")
p.add_argument("source", help="Input portrait JPG/PNG")
p.add_argument("--propose", action="store_true", help="Create skin proposal + preview, then stop for manual review")
p.add_argument("--skin-mask", help="Approved skin mask PNG (white = retouch area)")
p.add_argument("--protect-mask", help="Protected mask PNG (white = never edit)")
p.add_argument("--blemish-mask", help="Blemish mask PNG (white = remove; clipped to skin mask)")
p.add_argument("--output", default="retouched.png")
p.add_argument("--smoothing", type=float, default=0.18)
p.add_argument("--texture", type=float, default=1.0)
p.add_argument("--threshold", type=float, default=0.55)
a = p.parse_args()
source = Path(a.source)
if a.propose:
    result = propose_masks(source, a.threshold)
    root = Path("workspace") / source.stem
    root.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "skin_proposal.png"), result["skin_proposal"])
    cv2.imwrite(str(root / "skin_preview.jpg"), result["preview"])
    for name, mask in result["masks"].items():
        cv2.imwrite(str(root / f"{name}.png"), mask)
    (root / "segmentation_report.json").write_text(json.dumps(result["metadata"], indent=2), encoding="utf-8")
    print(f"Proposal saved to: {root.resolve()}\nReview skin_preview.jpg and edit skin_proposal.png. No retouch was applied.")
elif a.skin_mask:
    report = professional_retouch(source, a.output, approved_skin_mask_path=a.skin_mask,
        protected_mask_path=a.protect_mask, blemish_mask_path=a.blemish_mask,
        smoothing=a.smoothing, texture=a.texture)
    print(json.dumps(report, indent=2))
else:
    p.error("Use --propose first, or provide --skin-mask with an approved mask.")
