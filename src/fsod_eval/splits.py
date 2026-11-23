"""Image-disjoint support-pool / fixed-test split for episodic FSOD eval."""

from __future__ import annotations

import copy
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from coco_eval.segmentation import segmentation_is_nonempty


def _is_int_id(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _try_coerce_int_id(value: Any) -> int:
    if _is_int_id(value):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return int(value)


def _build_id_map(raw_ids: Sequence[Any]) -> Dict[Any, int]:
    """Map raw ids -> ints. Coerce when possible; otherwise remap sorted uniques to 1..N."""
    unique: List[Any] = list(dict.fromkeys(raw_ids))
    if not unique:
        return {}
    try:
        out = {v: _try_coerce_int_id(v) for v in unique}
        if len(set(out.values())) != len(out):
            raise ValueError("integer id collision after coerce")
        return out
    except (TypeError, ValueError):
        ordered = sorted(unique, key=lambda x: str(x))
        return {old: i for i, old in enumerate(ordered, start=1)}


def ensure_integer_coco_ids(coco: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure image and annotation ids are Python ints (pycocotools / fsod_eval assume this).

    Datasets like ArTaxOr use hex-string image ids and opaque string ann ids. Those are
    remapped to contiguous ints ``1..N`` (stable by sorted string form). Numeric ids that
    are already ints, or coercible via ``int()``, are kept/coerced without remapping.
    """
    images = coco.get("images", [])
    anns = coco.get("annotations", [])
    img_raw = [img["id"] for img in images] + [a["image_id"] for a in anns]
    ann_raw = [a["id"] for a in anns]
    if img_raw and all(_is_int_id(v) for v in img_raw) and all(
        _is_int_id(v) for v in ann_raw
    ):
        return coco

    img_map = _build_id_map(img_raw)
    ann_map = _build_id_map(ann_raw)
    out = copy.deepcopy(coco)
    for img in out.get("images", []):
        img["id"] = img_map[img["id"]]
    for ann in out.get("annotations", []):
        ann["id"] = ann_map[ann["id"]]
        ann["image_id"] = img_map[ann["image_id"]]
    return out


def _ann_image_ids(coco: Dict[str, Any]) -> Dict[int, List[dict]]:
    by_img: Dict[int, List[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        by_img[int(ann["image_id"])].append(ann)
    return by_img


def _image_categories(anns: Sequence[dict]) -> Set[int]:
    return {int(a["category_id"]) for a in anns}


def subset_coco_by_image_ids(coco: Dict[str, Any], image_ids: Set[int]) -> Dict[str, Any]:
    """Return a COCO dict containing only the given image ids and their annotations."""
    keep = {int(i) for i in image_ids}
    images = [img for img in coco.get("images", []) if int(img["id"]) in keep]
    anns = [a for a in coco.get("annotations", []) if int(a["image_id"]) in keep]
    return {
        "info": copy.deepcopy(coco.get("info", {})),
        "licenses": copy.deepcopy(coco.get("licenses", [])),
        "categories": copy.deepcopy(coco.get("categories", [])),
        "images": images,
        "annotations": anns,
    }


def drop_images_with_maskless_annotations(
    coco: Dict[str, Any],
    *,
    log_prefix: str = "[fsod_eval]",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Remove images that have any annotation without usable ``segmentation``.

    Annotations on those images are dropped with the image. Images with **no**
    annotations (category-filter negatives) are kept. Remaining annotations are
    required to have nonempty segmentation.

    Returns ``(cleaned_coco, stats)``.
    """
    by_img = _ann_image_ids(coco)
    drop_ids: Set[int] = set()
    n_maskless_anns = 0
    for img_id, anns in by_img.items():
        bad = [a for a in anns if not segmentation_is_nonempty(a.get("segmentation"))]
        if bad:
            drop_ids.add(int(img_id))
            n_maskless_anns += len(bad)

    keep_ids = {int(img["id"]) for img in coco.get("images", [])} - drop_ids
    cleaned = subset_coco_by_image_ids(coco, keep_ids)
    cleaned_anns = [
        a
        for a in cleaned.get("annotations", [])
        if segmentation_is_nonempty(a.get("segmentation"))
    ]
    cleaned = {
        **cleaned,
        "annotations": cleaned_anns,
    }
    stats = {
        "n_images_dropped_missing_segmentation": len(drop_ids),
        "n_annotations_on_dropped_images": sum(len(by_img[i]) for i in drop_ids),
        "n_maskless_annotations_seen": n_maskless_anns,
        "dropped_image_ids": sorted(drop_ids),
        "n_images_kept": len(cleaned.get("images", [])),
        "n_annotations_kept": len(cleaned_anns),
    }
    if drop_ids:
        print(
            f"{log_prefix} Dropped {len(drop_ids)} image(s) with "
            f"{n_maskless_anns} annotation(s) lacking segmentation "
            f"(kept {stats['n_images_kept']} images / {stats['n_annotations_kept']} anns)"
        )
    return cleaned, stats


def coco_has_maskless_annotations(coco: Dict[str, Any]) -> bool:
    """True if any annotation lacks usable segmentation."""
    return any(
        not segmentation_is_nonempty(a.get("segmentation"))
        for a in coco.get("annotations", [])
    )


def prefix_coco_image_file_names(
    coco: Dict[str, Any],
    subdir: Optional[str],
) -> Dict[str, Any]:
    """
    Prepend ``subdir/`` to bare ``file_name`` values (e.g. ``0930.jpg`` -> ``train/0930.jpg``).

    No-op when ``subdir`` is empty/None. Leaves names that already contain a path
    separator unchanged. Useful when train/test JSONs store basenames but images live
    under ``images_dir/<subdir>/``.
    """
    if not subdir:
        return coco
    prefix = str(subdir).strip().strip("/\\")
    if not prefix:
        return coco
    out = copy.deepcopy(coco)
    for img in out.get("images", []):
        fn = str(img.get("file_name", "")).replace("\\", "/")
        if not fn or "/" in fn:
            continue
        if fn.startswith(prefix + "/"):
            continue
        img["file_name"] = f"{prefix}/{fn}"
    return out


def filter_coco_by_category_ids(
    coco: Dict[str, Any],
    category_ids: Sequence[int],
) -> Dict[str, Any]:
    """
    Keep only annotations and categories for ``category_ids``.

    All images are retained. Images without a selected-category annotation become
    negative examples and are placed in the test set by the split function.
    """
    keep_cats = {int(c) for c in category_ids}
    if not keep_cats:
        raise ValueError("category_ids must be non-empty")

    anns = [a for a in coco.get("annotations", []) if int(a["category_id"]) in keep_cats]
    images = copy.deepcopy(coco.get("images", []))
    categories = [c for c in coco.get("categories", []) if int(c["id"]) in keep_cats]
    missing = keep_cats - {int(c["id"]) for c in categories}
    if missing:
        # Still allow filter if categories list is incomplete but anns exist.
        for cid in sorted(missing):
            if any(int(a["category_id"]) == cid for a in anns):
                categories.append({"id": cid, "name": str(cid), "supercategory": ""})
            else:
                raise ValueError(
                    f"category_id {cid} not found in COCO categories or annotations"
                )
    if not anns:
        raise ValueError(
            f"No annotations left after filtering to category_ids={sorted(keep_cats)}"
        )
    return {
        "info": copy.deepcopy(coco.get("info", {})),
        "licenses": copy.deepcopy(coco.get("licenses", [])),
        "categories": categories,
        "images": images,
        "annotations": anns,
    }


def split_support_pool_and_test(
    coco: Dict[str, Any],
    *,
    support_image_frac: float = 0.3,
    split_seed: int = 0,
    require_segmentation: bool = True,
    log_prefix: str = "[fsod_eval]",
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Split COCO by image into a support pool and a fixed test set.

    Image ids are assigned to at most one split (safe for multi-label images).

    When ``require_segmentation`` is True (default), images that have any
    annotation without usable segmentation are removed before the split so
    neither support nor test retains mask-less instances.

    Returns ``(support_pool, test_gt, manifest)``.
    """
    if not 0.0 < support_image_frac < 1.0:
        raise ValueError(f"support_image_frac must be in (0, 1); got {support_image_frac}")

    seg_stats: Optional[Dict[str, Any]] = None
    if require_segmentation:
        coco, seg_stats = drop_images_with_maskless_annotations(coco, log_prefix=log_prefix)

    by_img = _ann_image_ids(coco)
    annotated_ids = sorted(by_img.keys())
    all_image_ids = {int(img["id"]) for img in coco.get("images", [])}
    negative_ids = all_image_ids - set(annotated_ids)
    if len(annotated_ids) < 2:
        raise ValueError(
            f"Need at least 2 annotated images to split; found {len(annotated_ids)}"
            + (
                f" (after dropping {seg_stats['n_images_dropped_missing_segmentation']} "
                f"image(s) without segmentation)"
                if seg_stats and seg_stats.get("n_images_dropped_missing_segmentation")
                else ""
            )
        )

    # Prefer putting images into support so each category appears in both sets when possible.
    cat_to_images: Dict[int, List[int]] = defaultdict(list)
    for img_id, anns in by_img.items():
        for cat in _image_categories(anns):
            cat_to_images[cat].append(img_id)

    rng = random.Random(split_seed)
    support_ids: Set[int] = set()
    # Images without any selected-category annotation are target negatives. They
    # must only be test images so detections on them are evaluated as false positives.
    test_ids: Set[int] = set(negative_ids)

    def _pick_unassigned(candidates: List[int], *, forbidden: Set[int]) -> int | None:
        for img_id in candidates:
            if img_id not in support_ids and img_id not in test_ids and img_id not in forbidden:
                return img_id
        return None

    # Ensure every category with >=2 images has at least one image in each split,
    # without placing the same image in both splits (multi-label images).
    for _cat, img_list in sorted(cat_to_images.items()):
        uniq = sorted(set(img_list))
        rng.shuffle(uniq)
        already_support = [i for i in uniq if i in support_ids]
        already_test = [i for i in uniq if i in test_ids]
        if not already_support:
            pick = _pick_unassigned(uniq, forbidden=set())
            if pick is not None:
                support_ids.add(pick)
        if not already_test:
            pick = _pick_unassigned(uniq, forbidden=set())
            if pick is not None:
                test_ids.add(pick)
        # Rare single-image class not yet placed: keep in support when possible.
        if len(uniq) == 1:
            only = uniq[0]
            if only not in support_ids and only not in test_ids:
                support_ids.add(only)

    remaining = [i for i in annotated_ids if i not in support_ids and i not in test_ids]
    rng.shuffle(remaining)
    n_support_target = max(1, int(round(len(annotated_ids) * support_image_frac)))
    # Fill support up to target, then rest to test.
    for img_id in remaining:
        if len(support_ids) < n_support_target:
            support_ids.add(img_id)
        else:
            test_ids.add(img_id)

    # Ensure test is non-empty.
    if not test_ids and support_ids:
        move = sorted(support_ids)[-1]
        support_ids.remove(move)
        test_ids.add(move)

    overlap = support_ids & test_ids
    if overlap:
        raise RuntimeError(f"Bug: image ids in both splits: {sorted(overlap)[:10]}")

    support_pool = subset_coco_by_image_ids(coco, support_ids)
    test_gt = subset_coco_by_image_ids(coco, test_ids)

    rare = [
        int(c["id"])
        for c in coco.get("categories", [])
        if len(set(cat_to_images.get(int(c["id"]), []))) < 2
    ]
    manifest = {
        "split_seed": split_seed,
        "support_image_frac": support_image_frac,
        "require_segmentation": require_segmentation,
        "n_images_total": len(all_image_ids),
        "n_images_total_annotated": len(annotated_ids),
        "n_test_negative_images": len(negative_ids),
        "n_support_images": len(support_ids),
        "n_test_images": len(test_ids),
        "n_support_annotations": len(support_pool.get("annotations", [])),
        "n_test_annotations": len(test_gt.get("annotations", [])),
        "support_image_ids": sorted(support_ids),
        "test_image_ids": sorted(test_ids),
        "categories_with_fewer_than_2_images": rare,
    }
    if seg_stats is not None:
        filt: Dict[str, Any] = {
            k: v
            for k, v in seg_stats.items()
            if k != "dropped_image_ids"
        }
        dropped = seg_stats.get("dropped_image_ids") or []
        if len(dropped) <= 50:
            filt["dropped_image_ids"] = dropped
        else:
            filt["dropped_image_ids_head"] = dropped[:50]
            filt["n_dropped_image_ids_omitted"] = len(dropped) - 50
        manifest["segmentation_filter"] = filt
    return support_pool, test_gt, manifest
