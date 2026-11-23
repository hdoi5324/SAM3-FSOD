"""Segmentation-field helpers for COCO mask evaluation."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple


def segmentation_is_nonempty(segmentation: Any) -> bool:
    """Return True when a COCO ``segmentation`` field has usable mask geometry."""
    if not segmentation:
        return False
    if isinstance(segmentation, dict):
        return bool(segmentation.get("counts") or segmentation.get("size"))
    if isinstance(segmentation, list):
        if not segmentation:
            return False
        first = segmentation[0]
        if isinstance(first, (int, float)):
            return len(segmentation) >= 6
        return any(isinstance(ring, (list, tuple)) and len(ring) >= 6 for ring in segmentation)
    return False


def count_annotations_with_segmentation(annotations: Sequence[Dict[str, Any]]) -> Tuple[int, int]:
    """Return ``(with_segm, without_segm)`` counts for COCO annotation dicts."""
    with_segm = 0
    without_segm = 0
    for ann in annotations:
        if segmentation_is_nonempty(ann.get("segmentation")):
            with_segm += 1
        else:
            without_segm += 1
    return with_segm, without_segm


def filter_annotations_requiring_segmentation(
    coco_dict: Dict[str, Any],
    *,
    role: str,
    log_prefix: str = "[coco_eval]",
) -> Dict[str, Any]:
    """
    Drop annotations without usable ``segmentation`` for mask eval.

    Logs how many were kept vs skipped. Does not modify ``coco_dict`` in place.
    """
    anns = list(coco_dict.get("annotations", []))
    kept = [a for a in anns if segmentation_is_nonempty(a.get("segmentation"))]
    n_skip = len(anns) - len(kept)
    print(
        f"{log_prefix} {role}: {len(kept)} annotation(s) with segmentation, "
        f"{n_skip} skipped (empty/missing segmentation)"
    )
    out = dict(coco_dict)
    out["annotations"] = kept
    return out


def require_gt_segmentations(gt_coco: Dict[str, Any]) -> None:
    """Raise if ground truth has no mask annotations for segm eval."""
    with_segm, _ = count_annotations_with_segmentation(gt_coco.get("annotations", []))
    if with_segm == 0:
        raise ValueError(
            "iou_type=segm requires ground-truth annotations with non-empty "
            "segmentation (source point.polygon). None found after export/filter."
        )


def require_pred_segmentations_for_coco_file(pred_coco: Dict[str, Any]) -> None:
    """Raise if a predictions COCO JSON has no usable segmentations for segm eval."""
    with_segm, without_segm = count_annotations_with_segmentation(
        pred_coco.get("annotations", [])
    )
    if with_segm == 0:
        raise ValueError(
            "iou_type=segm requires prediction COCO annotations with non-empty "
            f"segmentation fields; found 0 with masks "
            f"({without_segm} annotation(s) without segmentation)."
        )
