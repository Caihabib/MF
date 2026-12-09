"""多模态检测结果融合与评估。

输入为视觉、红外等检测器输出的边界框和分数，使用带来源权重的加权框融合
(Weighted Box Fusion) 生成融合框，并可与标注文件进行匹配评估。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


@dataclass
class Detection:
    bbox: list[float]
    score: float
    class_id: str
    source: str = "unknown"


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def parse_detections(payload: Mapping | Sequence, source: str) -> list[Detection]:
    records = payload.get("detections", payload) if isinstance(payload, Mapping) else payload
    result = []
    for item in records:
        bbox = item.get("bbox") or item.get("box")
        if not bbox or len(bbox) != 4:
            raise ValueError("检测框必须是 [x1, y1, x2, y2]")
        x1, y1, x2, y2 = map(float, bbox)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("检测框必须满足 x2>x1 且 y2>y1")
        class_id = str(item.get("class_id") or item.get("category") or item.get("label") or "unknown")
        result.append(Detection([x1, y1, x2, y2], clamp(float(item.get("score", 1.0)), 0.0, 1.0), class_id, str(item.get("source") or source)))
    return result


def load_detection_file(path: str | Path, source: str) -> list[Detection]:
    return parse_detections(json.loads(Path(path).read_text(encoding="utf-8")), source)


def area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    xi1, yi1 = max(a[0], b[0]), max(a[1], b[1])
    xi2, yi2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def _weighted_box(detections: list[Detection], visual_weight: float, thermal_weight: float):
    weighted = []
    sources = set()
    for det in detections:
        source_weight = thermal_weight if det.source == "thermal" else visual_weight
        weight = max(det.score * source_weight, 1e-6)
        weighted.append((det, weight))
        sources.add(det.source)
    total = sum(weight for _, weight in weighted)
    box = [sum(det.bbox[index] * weight for det, weight in weighted) / total for index in range(4)]
    base_score = sum(det.score * weight for det, weight in weighted) / total
    agreement_bonus = 0.04 * max(0, len(sources) - 1)
    return box, clamp(base_score + agreement_bonus, 0.0, 1.0), sorted(sources)


def fuse_detections(visual: Sequence[Detection], thermal: Sequence[Detection], iou_threshold: float = 0.5, visual_weight: float = 0.55, thermal_weight: float = 0.45, score_threshold: float = 0.25) -> list[dict]:
    if not (0 <= iou_threshold <= 1):
        raise ValueError("iou_threshold 必须在 0 到 1 之间")
    candidates = list(visual) + list(thermal)
    candidates.sort(key=lambda item: item.score * (thermal_weight if item.source == "thermal" else visual_weight), reverse=True)
    clusters: list[dict] = []
    for det in candidates:
        matched = None
        for cluster in clusters:
            if cluster["class_id"] == det.class_id and iou(det.bbox, cluster["bbox"]) >= iou_threshold:
                matched = cluster
                break
        if matched is None:
            clusters.append({"class_id": det.class_id, "bbox": det.bbox.copy(), "members": [det]})
        else:
            matched["members"].append(det)
            matched["bbox"], matched["score"], matched["sources"] = _weighted_box(matched["members"], visual_weight, thermal_weight)
    fused = []
    for cluster in clusters:
        box, score, sources = _weighted_box(cluster["members"], visual_weight, thermal_weight)
        if score >= score_threshold:
            fused.append({"bbox": [round(v, 2) for v in box], "score": round(score, 4), "class_id": cluster["class_id"], "sources": sources, "member_count": len(cluster["members"])})
    return sorted(fused, key=lambda item: item["score"], reverse=True)


def _average_precision(tp_flags: list[int], total_gt: int) -> float:
    if total_gt == 0:
        return 0.0
    tp = fp = 0
    recalls, precisions = [0.0], [1.0]
    for flag in tp_flags:
        tp += flag
        fp += 0 if flag else 1
        recalls.append(tp / total_gt)
        precisions.append(tp / (tp + fp) if tp + fp else 0.0)
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    return sum((recalls[i] - recalls[i - 1]) * precisions[i] for i in range(1, len(recalls)))


def evaluate_detections(predictions: Sequence[Mapping], ground_truth: Sequence[Detection], iou_threshold: float = 0.5) -> dict:
    preds_by_class, gt_by_class = {}, {}
    for pred in predictions:
        preds_by_class.setdefault(str(pred["class_id"]), []).append(pred)
    for gt in ground_truth:
        gt_by_class.setdefault(gt.class_id, []).append(gt)
    per_class, aps = {}, []
    all_tp = all_fp = all_fn = 0
    for class_id in sorted(set(preds_by_class) | set(gt_by_class)):
        preds = sorted(preds_by_class.get(class_id, []), key=lambda item: float(item["score"]), reverse=True)
        gts = gt_by_class.get(class_id, [])
        matched: set[int] = set()
        flags = []
        for pred in preds:
            best_i, best_iou = -1, 0.0
            for i, gt in enumerate(gts):
                if i in matched:
                    continue
                score = iou(pred["bbox"], gt.bbox)
                if score > best_iou:
                    best_i, best_iou = i, score
            if best_i >= 0 and best_iou >= iou_threshold:
                matched.add(best_i)
                flags.append(1)
                all_tp += 1
            else:
                flags.append(0)
                all_fp += 1
        fn = len(gts) - len(matched)
        all_fn += fn
        tp, fp = sum(flags), sum(1 for x in flags if not x)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        ap = _average_precision(flags, len(gts))
        aps.append(ap)
        per_class[class_id] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "ap": round(ap, 4)}
    precision = all_tp / (all_tp + all_fp) if all_tp + all_fp else 0.0
    recall = all_tp / (all_tp + all_fn) if all_tp + all_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "mAP": round(sum(aps) / len(aps), 4) if aps else 0.0, "per_class": per_class}
