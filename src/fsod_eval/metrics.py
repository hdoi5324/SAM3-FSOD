"""Per-episode COCO metrics via coco_eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from coco_eval import (
    average_recall,
    compute_fixed_threshold_metrics,
    filter_annotations_requiring_segmentation,
    require_gt_segmentations,
    run_coco_eval_in_memory,
    summarize_stats,
)

FIXED_THRESHOLD_STAT_KEYS = ("precision", "recall", "f1")

PRED_FILENAMES = ("predictions_coco.json", "predictions.json")


def resolve_predictions_path(work_dir: Path) -> Path | None:
    """Prefer ``predictions_coco.json``, else ``predictions.json``, under ``work_dir``."""
    work_dir = Path(work_dir)
    for name in PRED_FILENAMES:
        cand = work_dir / name
        if cand.is_file():
            return cand
    return None


def load_predictions_as_coco_dict(
    pred_path: Path,
    test_gt: Dict[str, Any],
) -> Dict[str, Any] | None:
    """
    Load method predictions and normalize to a COCO dict for ``evaluate_predictions``.

    Accepts either a full COCO dict (``annotations`` key) or a COCO results list.
    Returns ``None`` if the file is missing or empty/invalid.
    """
    pred_path = Path(pred_path)
    if not pred_path.is_file():
        return None
    with pred_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return {
            "info": dict(test_gt.get("info") or {}),
            "licenses": list(test_gt.get("licenses") or []),
            "images": list(test_gt.get("images") or []),
            "categories": list(test_gt.get("categories") or []),
            "annotations": raw,
        }
    if isinstance(raw, dict) and "annotations" in raw:
        return raw
    return None


def per_class_ap_from_eval(ev: Any) -> Dict[int, Dict[str, float]]:
    """Per-category AP / AP50 / AP75 from an accumulated COCOeval object."""
    if not ev.eval or "precision" not in ev.eval:
        return {}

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

    out: Dict[int, Dict[str, float]] = {}
    for k_idx, cat_id in enumerate(p.catIds):
        out[int(cat_id)] = {
            "AP": _safe_mean(precision[:, :, k_idx, a_idx, m_idx]),
            "AP50": (
                _safe_mean(precision[t50, :, k_idx, a_idx, m_idx])
                if t50 is not None
                else float("nan")
            ),
            "AP75": (
                _safe_mean(precision[t75, :, k_idx, a_idx, m_idx])
                if t75 is not None
                else float("nan")
            ),
        }
    return out


def evaluate_predictions(
    test_gt: Dict[str, Any],
    predictions: Dict[str, Any],
    *,
    iou_types: Sequence[str] = ("bbox", "segm"),
    fixed_threshold_eval: bool = False,
    fixed_threshold_conf: float = 0.5,
    iou_threshold_for_counts: float = 0.5,
) -> Dict[str, Any]:
    """
    Run COCOeval for each iou_type and return a nested metrics dict.

    Shape: ``{iou_type: {"stats": {...}, "n_gt": int, "n_pred": int, "fixed_threshold": {...}?}}``
    """
    metrics: Dict[str, Any] = {}
    for iou_type in iou_types:
        gt = test_gt
        preds = list(predictions.get("annotations", []))
        if iou_type == "segm":
            gt = filter_annotations_requiring_segmentation(
                test_gt, role="episode_gt", log_prefix="[fsod_eval]"
            )
            require_gt_segmentations(gt)
            pred_coco = {
                **predictions,
                "annotations": preds,
            }
            pred_coco = filter_annotations_requiring_segmentation(
                pred_coco, role="episode_pred", log_prefix="[fsod_eval]"
            )
            preds = list(pred_coco.get("annotations", []))

        ev = run_coco_eval_in_memory(gt, preds, iou_type=iou_type)
        block: Dict[str, Any] = {
            "stats": summarize_stats(ev),
            "per_class": per_class_ap_from_eval(ev),
            "n_gt": len(gt.get("annotations", [])),
            "n_pred": len(preds),
            "AR50_100": average_recall(ev, iou=0.5, max_dets=100),
        }
        if fixed_threshold_eval:
            block["fixed_threshold"] = compute_fixed_threshold_metrics(
                ev,
                iou_thresh=float(iou_threshold_for_counts),
                conf_thresh=float(fixed_threshold_conf),
            )
        metrics[iou_type] = block
    return metrics


def write_metrics_json(metrics: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def write_timing_json(timing: Dict[str, Any], path: Path) -> None:
    """Write episode wall-clock timing next to metrics (mirrors NTTT ``timing.json``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
        f.write("\n")


def format_episode_summary_line(
    *,
    method: str,
    k_shot: int,
    seed: int,
    metrics: Dict[str, Any],
) -> str:
    parts = [f"[fsod_eval] {method} k={k_shot} seed={seed}"]
    timing = metrics.get("timing") or {}
    if timing.get("episode_seconds") is not None:
        parts.append(f"time={float(timing['episode_seconds']):.1f}s")
    for iou_type, payload in metrics.items():
        if iou_type == "timing" or not isinstance(payload, dict):
            continue
        stats = payload.get("stats") or {}
        ap = stats.get("AP", float("nan"))
        ap50 = stats.get("AP50", float("nan"))
        parts.append(f"{iou_type}: AP={ap:.4f} AP50={ap50:.4f}")
        ft = payload.get("fixed_threshold")
        if ft:
            parts.append(
                f"{iou_type}@thr: P={ft.get('precision', float('nan')):.4f} "
                f"R={ft.get('recall', float('nan')):.4f} "
                f"F1={ft.get('f1', float('nan')):.4f}"
            )
    return " | ".join(parts)
