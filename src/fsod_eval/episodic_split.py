"""Build fsod_eval support/test splits from an episodic YAML config (no inference)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from coco_eval.io import load_coco_json
from fsod_eval.cli import _ensure_fixed_split, _ensure_split, _maybe_cap_test_images
from fsod_eval.splits import (
    ensure_integer_coco_ids,
    filter_coco_by_category_ids,
    prefix_coco_image_file_names,
)


def build_split_from_episodic_config(
    config: Dict[str, Any],
    *,
    out_split_dir: Path,
    resume: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Rebuild the support/test split from an episodic config."""
    dataset = config.get("dataset") or {}
    evaluate = config.get("evaluate") or {}
    support_image_frac = float(dataset.get("support_image_frac", 0.3))
    split_seed = int(dataset.get("split_seed", 0))
    max_test_images = evaluate.get("max_test_images")

    support_pool_key = dataset.get("support_pool")
    test_gt_key = dataset.get("test_gt")
    coco_gt_key = dataset.get("coco_gt")
    category_ids = dataset.get("category_ids")
    if category_ids is not None:
        if isinstance(category_ids, (int, str)):
            category_ids = [int(category_ids)]
        else:
            category_ids = [int(c) for c in category_ids]

    if support_pool_key and test_gt_key:
        support_pool_path = Path(support_pool_key).expanduser().resolve()
        test_gt_path = Path(test_gt_key).expanduser().resolve()
        support_pool = load_coco_json(support_pool_path)
        test_gt = load_coco_json(test_gt_path)
        support_pool = prefix_coco_image_file_names(
            support_pool, dataset.get("support_image_subdir")
        )
        test_gt = prefix_coco_image_file_names(
            test_gt, dataset.get("test_image_subdir")
        )
        if category_ids is not None:
            support_pool = filter_coco_by_category_ids(support_pool, category_ids)
            test_gt = filter_coco_by_category_ids(test_gt, category_ids)
        support_geometry = str(
            evaluate.get("support_geometry", dataset.get("support_geometry", "auto"))
        )
        support_pool = ensure_integer_coco_ids(support_pool)
        test_gt = ensure_integer_coco_ids(test_gt)
        support_pool, test_gt, manifest = _ensure_fixed_split(
            support_pool,
            test_gt,
            out_split_dir,
            resume=resume,
            source={
                "support_pool": str(support_pool_path),
                "test_gt": str(test_gt_path),
                "support_image_subdir": dataset.get("support_image_subdir"),
                "test_image_subdir": dataset.get("test_image_subdir"),
            },
            require_segmentation=(
                support_geometry
                not in ("bbox", "polygon_from_bbox", "polygon_from_bbox_and_box")
            ),
        )
        support_pool = ensure_integer_coco_ids(support_pool)
        test_gt = ensure_integer_coco_ids(test_gt)
    elif coco_gt_key:
        coco_gt_path = Path(coco_gt_key).expanduser().resolve()
        coco_gt = load_coco_json(coco_gt_path)
        if category_ids is not None:
            coco_gt = filter_coco_by_category_ids(coco_gt, category_ids)
        coco_gt = ensure_integer_coco_ids(coco_gt)
        support_geometry = str(
            evaluate.get("support_geometry", dataset.get("support_geometry", "auto"))
        )
        support_pool, test_gt, manifest = _ensure_split(
            coco_gt,
            out_split_dir,
            support_image_frac=support_image_frac,
            split_seed=split_seed,
            resume=resume,
            # Bbox-only COCO: keep maskless anns for bbox / polygon_from_bbox*.
            require_segmentation=(
                support_geometry
                not in ("bbox", "polygon_from_bbox", "polygon_from_bbox_and_box")
            ),
        )
        support_pool = ensure_integer_coco_ids(support_pool)
        test_gt = ensure_integer_coco_ids(test_gt)
    else:
        raise ValueError(
            "dataset must set coco_gt or both support_pool and test_gt"
        )

    test_gt = _maybe_cap_test_images(test_gt, max_test_images)
    return support_pool, test_gt, manifest
