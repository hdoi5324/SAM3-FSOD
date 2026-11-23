"""COCOeval runners and summary helpers."""

from __future__ import annotations

import copy
import pathlib
from typing import Any, Dict, List

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# pycocotools summarize() order for det/segm
_STAT_NAMES = (
    "AP",
    "AP50",
    "AP75",
    "APs",
    "APm",
    "APl",
    "AR1",
    "AR10",
    "AR100",
    "ARs",
    "ARm",
    "ARl",
)


def coco_dt_from_gt_and_preds(coco_gt: COCO, pred_annotations: list[dict]) -> COCO:
    """
    Wrap ``coco_gt.loadRes`` for detection/segm results.

    ``pycocotools`` ``loadRes`` assumes ``len(anns) > 0`` (uses ``anns[0]``), so empty
    prediction lists build a sibling COCO by hand.
    """
    if pred_annotations:
        return coco_gt.loadRes(pred_annotations)

    coco_dt = COCO()
    coco_dt.dataset = {
        "info": copy.deepcopy(coco_gt.dataset.get("info", {})),
        "images": copy.deepcopy(coco_gt.dataset["images"]),
        "categories": copy.deepcopy(coco_gt.dataset["categories"]),
        "annotations": [],
    }
    coco_dt.createIndex()
    print("Loading and preparing results... (0 predictions)")
    return coco_dt


def run_coco_eval_in_memory(
    gt_coco: Dict[str, Any],
    pred_annotations: List[Dict[str, Any]],
    *,
    iou_type: str = "bbox",
) -> COCOeval:
    """Run COCOeval from an in-memory GT dict and a list of prediction annotations."""
    coco_gt = COCO()
    coco_gt.dataset = gt_coco
    coco_gt.createIndex()
    coco_dt = coco_dt_from_gt_and_preds(coco_gt, pred_annotations)
    eval_obj = COCOeval(coco_gt, coco_dt, iou_type)
    eval_obj.evaluate()
    eval_obj.accumulate()
    eval_obj.summarize()
    return eval_obj


def run_coco_eval(
    ground_truth_json: pathlib.Path,
    prediction_json: pathlib.Path,
    iou_type: str = "bbox",
) -> COCOeval:
    """Run ``COCOeval`` from on-disk COCO JSON files."""
    coco_gt = COCO(str(ground_truth_json))
    coco_dt = COCO(str(prediction_json))
    eval_obj = COCOeval(coco_gt, coco_dt, iou_type)
    eval_obj.evaluate()
    eval_obj.accumulate()
    eval_obj.summarize()
    return eval_obj


def summarize_stats(ev: COCOeval) -> Dict[str, float]:
    """Map ``ev.stats`` to named AP/AR keys for JSON logging."""
    stats = getattr(ev, "stats", None)
    if stats is None:
        return {}
    out: Dict[str, float] = {}
    for name, value in zip(_STAT_NAMES, stats):
        out[name] = float(value)
    return out


def average_recall(
    ev: COCOeval,
    *,
    iou: float = 0.5,
    max_dets: int = 100,
    area: str = "all",
) -> float:
    """Mean per-class recall from an accumulated COCOeval object.

    Official ``AR@100`` averages IoU 0.50:0.95. This helper is the same
    protocol at a single IoU (typically 0.5 → AR50@100).
    """
    if not ev.eval or "recall" not in ev.eval:
        return float("nan")
    p = ev.params
    thr_hits = np.where(np.isclose(p.iouThrs, float(iou)))[0]
    if thr_hits.size == 0:
        return float("nan")
    t_idx = int(thr_hits[0])
    if area not in p.areaRngLbl:
        return float("nan")
    a_idx = p.areaRngLbl.index(area)
    if max_dets in p.maxDets:
        m_idx = p.maxDets.index(int(max_dets))
    else:
        m_idx = p.maxDets.index(max(p.maxDets))
    rec = np.asarray(ev.eval["recall"][t_idx, :, a_idx, m_idx], dtype=np.float64)
    valid = rec[rec > -1]
    if valid.size == 0:
        return float("nan")
    return float(np.mean(valid))


def print_per_class_ap(ev: COCOeval) -> None:
    """Print per-class AP, AP50, and AP75 from accumulated COCOeval tensors."""
    if not ev.eval or "precision" not in ev.eval:
        raise ValueError("COCOeval precision tensor missing; run accumulate() first.")

    p = ev.params
    precision = ev.eval["precision"]
    a_idx = p.areaRngLbl.index("all")
    m_idx = p.maxDets.index(max(p.maxDets))

    def _safe_mean(arr: np.ndarray) -> float:
        valid = arr[arr > -1]
        if valid.size == 0:
            return float("nan")
        return float(np.mean(valid))

    t50 = (
        int(np.where(np.isclose(p.iouThrs, 0.5))[0][0])
        if np.any(np.isclose(p.iouThrs, 0.5))
        else None
    )
    t75 = (
        int(np.where(np.isclose(p.iouThrs, 0.75))[0][0])
        if np.any(np.isclose(p.iouThrs, 0.75))
        else None
    )
    cat_name_by_id = {
        int(c["id"]): str(c.get("name", c["id"]))
        for c in ev.cocoGt.dataset.get("categories", [])
    }

    print("Per-class AP (area=all, maxDets=max):")
    for k_idx, cat_id in enumerate(p.catIds):
        ap = _safe_mean(precision[:, :, k_idx, a_idx, m_idx])
        ap50 = (
            _safe_mean(precision[t50, :, k_idx, a_idx, m_idx])
            if t50 is not None
            else float("nan")
        )
        ap75 = (
            _safe_mean(precision[t75, :, k_idx, a_idx, m_idx])
            if t75 is not None
            else float("nan")
        )
        cat_name = cat_name_by_id.get(int(cat_id), str(cat_id))
        print(
            f"  cat_id={int(cat_id):>4} ({cat_name}): "
            f"AP={ap:.4f}, AP50={ap50:.4f}, AP75={ap75:.4f}"
        )
