"""Fixed-threshold TP/FP/FN counts from a completed COCOeval."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from pycocotools.cocoeval import COCOeval


def _eval_img_coco_default_slice(ev: COCOeval, img_id: int, cat_id: int) -> dict | None:
    """
    COCOeval produces one entry per (image, category, area range, maxDets).
    Use the full ``areaRng`` bucket and the largest ``maxDets`` (same slice as AP @ maxDets=100).
    """
    ar0 = tuple(map(float, ev.params.areaRng[0]))
    max_det = int(ev.params.maxDets[-1])
    for ei in ev.evalImgs:
        if ei is None:
            continue
        if ei["image_id"] == img_id and ei["category_id"] == cat_id:
            if tuple(map(float, ei["aRng"])) == ar0 and int(ei["maxDet"]) == max_det:
                return ei
    return None


def fixed_threshold_tp_fp_fn_by_category(
    ev: COCOeval,
    *,
    iou_thresh: float,
    conf_thresh: float,
) -> tuple[dict[int, tuple[int, int, int]], tuple[int, int, int]]:
    """
    TP/FP/FN per ``category_id`` and global totals using COCOeval's greedy matching.

    ``dtMatches`` holds matched **ground-truth annotation ids** (or 0); detections with
    ``dtIgnore`` set are excluded from TP/FP the same way as in ``accumulate()``.
    """
    iou_row = np.where(np.isclose(ev.params.iouThrs, iou_thresh))[0]
    if len(iou_row) != 1:
        raise ValueError(
            f"iou_thresh {iou_thresh} must appear in ev.params.iouThrs; "
            f"set params.iouThrs before evaluate() to include it."
        )
    ti = int(iou_row[0])

    by_cat: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    g_tp = g_fp = g_fn = 0

    for img_id in ev.params.imgIds:
        for cat_id in ev.params.catIds:
            e = _eval_img_coco_default_slice(ev, img_id, cat_id)
            if e is None:
                continue

            dt_scores = np.asarray(e["dtScores"], dtype=np.float64)
            dt_matches = np.asarray(e["dtMatches"][ti], dtype=np.float64)
            dt_ignore = np.asarray(e["dtIgnore"][ti], dtype=bool)
            gt_ids = e["gtIds"]
            gt_ignore = np.asarray(e["gtIgnore"], dtype=bool)

            relevant = np.where(dt_scores >= conf_thresh)[0]
            matched_gt: set[int] = set()

            tp = fp = 0
            for di in relevant:
                if dt_ignore[di]:
                    continue
                gid = int(dt_matches[di])
                if gid > 0:
                    tp += 1
                    matched_gt.add(gid)
                else:
                    fp += 1

            fn = 0
            for i, gid in enumerate(gt_ids):
                if gt_ignore[i]:
                    continue
                if int(gid) not in matched_gt:
                    fn += 1

            c = by_cat[cat_id]
            c[0] += tp
            c[1] += fp
            c[2] += fn
            g_tp += tp
            g_fp += fp
            g_fn += fn

    return {k: (v[0], v[1], v[2]) for k, v in by_cat.items()}, (g_tp, g_fp, g_fn)


def tp_fp_fn_at_thresholds(
    ev: COCOeval,
    *,
    iou_thresh: float,
    conf_thresh: float,
) -> tuple[int, int, int]:
    """Aggregate TP/FP/FN over all categories (same matching as fixed-threshold breakdown)."""
    _, (tp, fp, fn) = fixed_threshold_tp_fp_fn_by_category(
        ev, iou_thresh=iou_thresh, conf_thresh=conf_thresh
    )
    return tp, fp, fn


def _f1(pr: float, rc: float) -> float:
    if np.isnan(pr) or np.isnan(rc) or (pr + rc) <= 0:
        return float("nan")
    return float(2.0 * pr * rc / (pr + rc))


def compute_fixed_threshold_metrics(
    ev: COCOeval,
    *,
    iou_thresh: float,
    conf_thresh: float,
) -> dict[str, Any]:
    """Re-run matching at one IoU threshold and return TP/FP/FN + P/R/F1 (micro + per category)."""
    ev.params.iouThrs = np.asarray([iou_thresh], dtype=np.float64)
    ev.params.catIds = sorted(ev.cocoGt.getCatIds())
    ev.evaluate()

    by_cat, (tp, fp, fn) = fixed_threshold_tp_fp_fn_by_category(
        ev, iou_thresh=iou_thresh, conf_thresh=conf_thresh
    )

    cat_name_by_id = {
        int(c["id"]): str(c.get("name", c["id"]))
        for c in ev.cocoGt.dataset.get("categories", [])
    }

    p_micro = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    r_micro = tp / (tp + fn) if (tp + fn) > 0 else float("nan")

    by_category: dict[str, dict[str, Any]] = {}
    for cat_id in sorted(ev.params.catIds):
        tpc, fpc, fnc = by_cat.get(cat_id, (0, 0, 0))
        pc = tpc / (tpc + fpc) if (tpc + fpc) > 0 else float("nan")
        rc = tpc / (tpc + fnc) if (tpc + fnc) > 0 else float("nan")
        by_category[str(int(cat_id))] = {
            "name": cat_name_by_id.get(int(cat_id), str(cat_id)),
            "tp": tpc,
            "fp": fpc,
            "fn": fnc,
            "precision": pc,
            "recall": rc,
            "f1": _f1(pc, rc),
        }

    return {
        "iou_threshold": float(iou_thresh),
        "conf_threshold": float(conf_thresh),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": p_micro,
        "recall": r_micro,
        "f1": _f1(p_micro, r_micro),
        "by_category": by_category,
    }


def run_fixed_threshold_eval(
    ev: COCOeval, *, iou_thresh: float, conf_thresh: float
) -> None:
    """Configure ``ev`` for a single IoU, re-run matching, then print counts / P / R / F1."""

    def _fmt_metric(x: float) -> str:
        return f"{x:.4f}" if not np.isnan(x) else "n/a"

    metrics = compute_fixed_threshold_metrics(
        ev, iou_thresh=iou_thresh, conf_thresh=conf_thresh
    )

    print(
        f"Fixed threshold @ IoU>={iou_thresh}, score>={conf_thresh}: "
        f"TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}"
    )
    print(f"  Precision (micro): {_fmt_metric(metrics['precision'])}")
    print(f"  Recall (micro): {_fmt_metric(metrics['recall'])}")
    print(f"  F1 (micro): {_fmt_metric(metrics['f1'])}")

    print("  Per-category (same threshold):")
    for cat_id, block in metrics["by_category"].items():
        print(
            f"    cat_id={int(cat_id):>4} ({block['name']}): "
            f"TP={block['tp']}, FP={block['fp']}, FN={block['fn']} | "
            f"P={_fmt_metric(block['precision'])}, "
            f"R={_fmt_metric(block['recall'])}, "
            f"F1={_fmt_metric(block['f1'])}"
        )
