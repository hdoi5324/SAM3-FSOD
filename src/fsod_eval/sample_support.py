"""Seeded K-shot support sampling from a fixed support pool (per category)."""

from __future__ import annotations

import copy
import random
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple


def sample_k_shot_support(
    support_pool: Dict[str, Any],
    *,
    k_shot: int,
    seed: int,
) -> Tuple[Dict[str, Any], List[int]]:
    """
    Sample up to ``k_shot`` annotations per ``category_id`` from the support pool.

    Returns ``(support_coco, selected_ann_ids)``.
    """
    if k_shot <= 0:
        raise ValueError(f"k_shot must be >= 1; got {k_shot}")

    by_cat: Dict[int, List[dict]] = defaultdict(list)
    for ann in support_pool.get("annotations", []):
        by_cat[int(ann["category_id"])].append(ann)

    rng = random.Random(seed)
    selected: List[dict] = []
    selected_ids: List[int] = []
    for cat_id in sorted(by_cat.keys()):
        anns = list(by_cat[cat_id])
        rng.shuffle(anns)
        take = anns[: min(k_shot, len(anns))]
        for ann in take:
            selected.append(ann)
            selected_ids.append(int(ann["id"]))

    image_ids = {int(a["image_id"]) for a in selected}
    images = [img for img in support_pool.get("images", []) if int(img["id"]) in image_ids]
    support = {
        "info": copy.deepcopy(support_pool.get("info", {})),
        "licenses": copy.deepcopy(support_pool.get("licenses", [])),
        "categories": copy.deepcopy(support_pool.get("categories", [])),
        "images": images,
        "annotations": selected,
    }
    return support, selected_ids


def count_per_category(annotations: Sequence[dict]) -> Dict[int, int]:
    counts: Dict[int, int] = defaultdict(int)
    for ann in annotations:
        counts[int(ann["category_id"])] += 1
    return dict(counts)


def split_support_coco_by_category(
    support_coco: Dict[str, Any],
) -> Dict[int, Dict[str, Any]]:
    """
    Split a (possibly multi-class) support COCO into one single-class COCO per category.

    Used for multiclass episodic detect: encode each class support set separately, then
    merge detections with class-agnostic NMS.
    """
    by_cat: Dict[int, List[dict]] = defaultdict(list)
    for ann in support_coco.get("annotations", []):
        by_cat[int(ann["category_id"])].append(ann)

    cat_meta = {
        int(c["id"]): copy.deepcopy(c) for c in support_coco.get("categories", [])
    }
    out: Dict[int, Dict[str, Any]] = {}
    for cat_id in sorted(by_cat.keys()):
        anns = by_cat[cat_id]
        image_ids = {int(a["image_id"]) for a in anns}
        images = [
            img for img in support_coco.get("images", []) if int(img["id"]) in image_ids
        ]
        categories = [cat_meta[cat_id]] if cat_id in cat_meta else [
            {"id": cat_id, "name": str(cat_id), "supercategory": ""}
        ]
        out[cat_id] = {
            "info": copy.deepcopy(support_coco.get("info", {})),
            "licenses": copy.deepcopy(support_coco.get("licenses", [])),
            "categories": categories,
            "images": images,
            "annotations": anns,
        }
    return out
