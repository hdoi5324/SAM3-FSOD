"""Unit tests for shared coco_eval package (segm helpers + in-memory mask eval)."""

from __future__ import annotations

import pytest

from coco_eval import (
    average_recall,
    count_annotations_with_segmentation,
    filter_annotations_requiring_segmentation,
    fixed_threshold_tp_fp_fn_by_category,
    require_gt_segmentations,
    require_pred_segmentations_for_coco_file,
    run_coco_eval_in_memory,
    segmentation_is_nonempty,
    summarize_stats,
)


def _square_ring(x0: float, y0: float, size: float = 10.0) -> list[float]:
    x1, y1 = x0 + size, y0 + size
    return [x0, y0, x1, y0, x1, y1, x0, y1]


def _mini_coco(*, with_segm: bool, score: float | None = None) -> dict:
    seg = [_square_ring(10, 10)] if with_segm else []
    ann: dict = {
        "id": 1,
        "image_id": 1,
        "category_id": 1,
        "bbox": [10.0, 10.0, 10.0, 10.0],
        "area": 100.0,
        "iscrowd": 0,
        "segmentation": seg,
    }
    if score is not None:
        ann["score"] = score
    return {
        "info": {},
        "licenses": [],
        "categories": [{"id": 1, "name": "obj", "supercategory": ""}],
        "images": [{"id": 1, "width": 100, "height": 100, "file_name": "a.jpg"}],
        "annotations": [ann],
    }


def test_segmentation_is_nonempty_polygon_and_empty():
    assert segmentation_is_nonempty([_square_ring(0, 0)])
    assert not segmentation_is_nonempty([])
    assert not segmentation_is_nonempty(None)
    assert not segmentation_is_nonempty([[1.0, 2.0]])


def test_count_and_filter_annotations_requiring_segmentation():
    coco = {
        "annotations": [
            {"id": 1, "segmentation": [_square_ring(0, 0)]},
            {"id": 2, "segmentation": []},
            {"id": 3, "segmentation": None},
        ]
    }
    with_segm, without = count_annotations_with_segmentation(coco["annotations"])
    assert with_segm == 1
    assert without == 2

    filtered = filter_annotations_requiring_segmentation(coco, role="test")
    assert len(filtered["annotations"]) == 1
    assert filtered["annotations"][0]["id"] == 1
    assert len(coco["annotations"]) == 3


def test_require_gt_segmentations_raises_when_empty():
    with pytest.raises(ValueError, match="iou_type=segm"):
        require_gt_segmentations(_mini_coco(with_segm=False))


def test_require_pred_coco_segmentations_raises_when_empty():
    with pytest.raises(ValueError, match="prediction COCO"):
        require_pred_segmentations_for_coco_file(_mini_coco(with_segm=False))


def test_run_coco_eval_in_memory_segm_smoke():
    gt = _mini_coco(with_segm=True)
    pred_ann = dict(gt["annotations"][0])
    pred_ann["score"] = 0.9
    ev = run_coco_eval_in_memory(gt, [pred_ann], iou_type="segm")
    assert ev is not None
    assert ev.eval is not None
    assert "precision" in ev.eval
    stats = summarize_stats(ev)
    assert "AP" in stats
    assert "AP50" in stats


def test_average_recall_perfect_match_at_iou50():
    gt = _mini_coco(with_segm=False)
    pred_ann = dict(gt["annotations"][0])
    pred_ann["score"] = 0.9
    ev = run_coco_eval_in_memory(gt, [pred_ann], iou_type="bbox")
    assert average_recall(ev, iou=0.5, max_dets=100) == pytest.approx(1.0)


def test_fixed_threshold_tp_fp_fn_perfect_match():
    import numpy as np

    gt = _mini_coco(with_segm=False)
    pred_ann = dict(gt["annotations"][0])
    pred_ann["score"] = 0.95
    ev = run_coco_eval_in_memory(gt, [pred_ann], iou_type="bbox")
    ev.params.iouThrs = np.asarray([0.5], dtype=np.float64)
    ev.evaluate()

    by_cat, (tp, fp, fn) = fixed_threshold_tp_fp_fn_by_category(
        ev, iou_thresh=0.5, conf_thresh=0.5
    )
    assert tp == 1
    assert fp == 0
    assert fn == 0
    assert by_cat[1] == (1, 0, 0)


def test_fixed_threshold_low_score_counts_as_fn():
    import numpy as np

    gt = _mini_coco(with_segm=False)
    pred_ann = dict(gt["annotations"][0])
    pred_ann["score"] = 0.1
    ev = run_coco_eval_in_memory(gt, [pred_ann], iou_type="bbox")
    ev.params.iouThrs = np.asarray([0.5], dtype=np.float64)
    ev.evaluate()

    _, (tp, fp, fn) = fixed_threshold_tp_fp_fn_by_category(
        ev, iou_thresh=0.5, conf_thresh=0.5
    )
    assert tp == 0
    assert fp == 0
    assert fn == 1
