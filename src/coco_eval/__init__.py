"""Shared COCO evaluation helpers (metrics + I/O, standalone, no dataset-API code)."""

from coco_eval.evaluate import (
    average_recall,
    coco_dt_from_gt_and_preds,
    print_per_class_ap,
    run_coco_eval,
    run_coco_eval_in_memory,
    summarize_stats,
)
from coco_eval.fixed_threshold import (
    compute_fixed_threshold_metrics,
    fixed_threshold_tp_fp_fn_by_category,
    run_fixed_threshold_eval,
    tp_fp_fn_at_thresholds,
)
from coco_eval.io import load_coco_json, write_coco_json, write_temp_coco_json
from coco_eval.segmentation import (
    count_annotations_with_segmentation,
    filter_annotations_requiring_segmentation,
    require_gt_segmentations,
    require_pred_segmentations_for_coco_file,
    segmentation_is_nonempty,
)

__all__ = [
    "average_recall",
    "coco_dt_from_gt_and_preds",
    "compute_fixed_threshold_metrics",
    "count_annotations_with_segmentation",
    "filter_annotations_requiring_segmentation",
    "fixed_threshold_tp_fp_fn_by_category",
    "load_coco_json",
    "print_per_class_ap",
    "require_gt_segmentations",
    "require_pred_segmentations_for_coco_file",
    "run_coco_eval",
    "run_coco_eval_in_memory",
    "run_fixed_threshold_eval",
    "segmentation_is_nonempty",
    "summarize_stats",
    "tp_fp_fn_at_thresholds",
    "write_coco_json",
    "write_temp_coco_json",
]
