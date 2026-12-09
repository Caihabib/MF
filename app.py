"""MF 多模态检测融合研究原型服务。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from mf.fusion import evaluate_detections, fuse_detections, parse_detections

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="MF 多模态融合目标检测研究原型", version="1.0.0")

class FusionRequest(BaseModel):
    visual: list[dict[str, Any]]
    thermal: list[dict[str, Any]]
    ground_truth: list[dict[str, Any]] | None = None
    iou_threshold: float = Field(0.5, ge=0, le=1)
    visual_weight: float = Field(0.55, ge=0, le=1)
    thermal_weight: float = Field(0.45, ge=0, le=1)
    score_threshold: float = Field(0.25, ge=0, le=1)

@app.get("/")
async def index():
    return FileResponse(ROOT / "index.html")

@app.get("/health")
async def health():
    return {"status": "ok", "service": "MF", "fusion": "weighted-box-fusion"}

@app.post("/api/fuse")
async def fuse(request: FusionRequest):
    try:
        visual = parse_detections(request.visual, "visual")
        thermal = parse_detections(request.thermal, "thermal")
        fused = fuse_detections(visual, thermal, request.iou_threshold, request.visual_weight, request.thermal_weight, request.score_threshold)
        payload = {"ok": True, "visual_count": len(visual), "thermal_count": len(thermal), "fused_count": len(fused), "fused": fused}
        if request.ground_truth is not None:
            gt = parse_detections(request.ground_truth, "ground_truth")
            payload["metrics"] = evaluate_detections(fused, gt, request.iou_threshold)
        return payload
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get("/examples/{filename}")
async def example_file(filename: str):
    if filename not in {"visual_detections.json", "thermal_detections.json", "ground_truth.json"}:
        raise HTTPException(status_code=404, detail="示例文件不存在")
    return FileResponse(ROOT / "examples" / filename)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8020, log_level="info")
