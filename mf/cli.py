"""命令行融合工具。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mf.fusion import evaluate_detections, fuse_detections, load_detection_file

ROOT = Path(__file__).resolve().parent.parent

def main() -> int:
    parser = argparse.ArgumentParser(description="融合视觉与热成像检测结果")
    parser.add_argument("--visual", default=str(ROOT / "examples" / "visual_detections.json"))
    parser.add_argument("--thermal", default=str(ROOT / "examples" / "thermal_detections.json"))
    parser.add_argument("--ground-truth", default=str(ROOT / "examples" / "ground_truth.json"))
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--visual-weight", type=float, default=0.55)
    parser.add_argument("--thermal-weight", type=float, default=0.45)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "fusion_result.json"))
    args = parser.parse_args()
    visual = load_detection_file(args.visual, "visual")
    thermal = load_detection_file(args.thermal, "thermal")
    fused = fuse_detections(visual, thermal, args.iou, args.visual_weight, args.thermal_weight)
    payload = {"fused": fused, "visual_count": len(visual), "thermal_count": len(thermal)}
    if Path(args.ground_truth).exists():
        gt = load_detection_file(args.ground_truth, "ground_truth")
        payload["metrics"] = evaluate_detections(fused, gt, args.iou)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"结果文件: {output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
