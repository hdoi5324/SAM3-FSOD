"""FSOD-VFM PASCAL VOC few-shot detection splits (fixed k-shot support JSONs).

Protocol source (ICLR 2026 FSOD-VFM):
  https://github.com/Intellindust-AI-Lab/FSOD-VFM

Shipped support files (``official`` branch)::

  data/Pascal/vocsplit/split{1,2,3}/{k}shot_seed33.json

  e.g. https://github.com/Intellindust-AI-Lab/FSOD-VFM/blob/official/data/Pascal/vocsplit/split1/1shot_seed33.json

Query set: VOC2007 test in COCO format (``voc07test_coco_format.json``), evaluated with
COCOeval ``bbox`` restricted to the novel classes for that split
(``run_scripts/run_pascal.sh``, ``metric.run_coco_eval(..., filter_by_categories=True)``).

Novel-class lists match their shell tips / ``--target_categories``::

  split1: bus sofa cow bird motorbike
  split2: horse aeroplane bottle sofa cow
  split3: cat motorbike boat sofa sheep

These JSONs are also mirrored under some FSS-SAM3 checkouts as
``data/PascalVOC/vocsplit/``; the canonical FSOD protocol reference is FSOD-VFM.
This is distinct from FsDet/TFA ``box_{k}shot_{class}_train.txt`` lists and from
``fss_eval`` PASCAL-5i segmentation episodes.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from PIL import Image

from fsod_eval.fsdet_splits import _name_to_category_id
from fsod_eval.splits import filter_coco_by_category_ids

# Novel classes per split — same sets / order as FSOD-VFM run_pascal.sh tips.
# https://github.com/Intellindust-AI-Lab/FSOD-VFM/blob/official/run_scripts/run_pascal.sh
FSOD_VFM_PASCAL_NOVEL: Dict[int, List[str]] = {
    1: ["bus", "sofa", "cow", "bird", "motorbike"],
    2: ["horse", "aeroplane", "bottle", "sofa", "cow"],
    3: ["cat", "motorbike", "boat", "sofa", "sheep"],
}


def pascal_support_json_path(
    benchmark_root: Path,
    *,
    split: int,
    k_shot: int,
    seed: int = 33,
) -> Path:
    """Path to FSOD-VFM ``{k}shot_seed{seed}.json`` under ``vocsplit/split{N}/``."""
    return (
        Path(benchmark_root)
        / "vocsplit"
        / f"split{int(split)}"
        / f"{int(k_shot)}shot_seed{int(seed)}.json"
    )


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_shot_image_path(images_root: Path, rel_path: str) -> Path:
    rel = rel_path.replace("\\", "/")
    candidates = [
        images_root / rel_path,
        images_root / rel,
        images_root / Path(rel).name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not resolve support image {rel_path!r} under images_root={images_root}"
    )


def _shot_file_name(images_root: Path, rel_path: str) -> str:
    path = _resolve_shot_image_path(images_root, rel_path)
    try:
        return str(path.relative_to(images_root))
    except ValueError:
        return str(path)


def build_support_pool_from_shot_json(
    shot_data: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    class_names: Sequence[str],
    images_root: Path,
    categories: Sequence[dict],
    category_id: int,
    k_shot: int,
    image_id_start: int = 1_000_000,
    ann_id_start: int = 1_000_000,
) -> Dict[str, Any]:
    """Build a single-class COCO support pool from an FSOD-VFM shot JSON entry."""
    images: List[dict] = []
    annotations: List[dict] = []
    image_id = image_id_start
    ann_id = ann_id_start

    for class_name in class_names:
        items = list(shot_data.get(class_name, []))
        if not items:
            raise ValueError(f"No support items for class {class_name!r} in shot JSON")
        for item in items[:k_shot]:
            rel_path = str(item["image"])
            img_path = _resolve_shot_image_path(images_root, rel_path)
            with Image.open(img_path) as im:
                width, height = im.size
            file_name = _shot_file_name(images_root, rel_path)
            images.append(
                {
                    "id": image_id,
                    "file_name": file_name,
                    "width": int(width),
                    "height": int(height),
                }
            )
            x, y, w, h = [float(v) for v in item["bbox"]]
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": int(category_id),
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                    "segmentation": [],
                }
            )
            image_id += 1
            ann_id += 1

    return {
        "info": {"description": "FSOD-VFM fixed support pool"},
        "licenses": [],
        "categories": copy.deepcopy(list(categories)),
        "images": images,
        "annotations": annotations,
    }


def build_fsod_vfm_pascal_split(
    coco_gt: Dict[str, Any],
    *,
    split: int,
    images_root: Path,
    benchmark_root: Path,
    k_shot: int,
    support_seed: int = 33,
) -> tuple[Dict[int, Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """
    Return (class_support_by_cat_id, test_gt, manifest) for one FSOD-VFM PASCAL split.

    Multiclass: all novel classes in the split share one query set (VOC07 test,
    novel annotations only). Support instances come from the fixed shot JSON.
    """
    novel_classes = list(FSOD_VFM_PASCAL_NOVEL[int(split)])
    novel_cat_ids = [_name_to_category_id(coco_gt, name) for name in novel_classes]
    test_gt = filter_coco_by_category_ids(coco_gt, novel_cat_ids)
    categories = copy.deepcopy(list(test_gt.get("categories", [])))

    support_json = pascal_support_json_path(
        benchmark_root,
        split=split,
        k_shot=k_shot,
        seed=support_seed,
    )
    if not support_json.is_file():
        raise FileNotFoundError(
            f"FSOD-VFM support JSON not found: {support_json}\n"
            "Clone https://github.com/Intellindust-AI-Lab/FSOD-VFM (official branch) "
            "or point dataset.benchmark_root at a tree that contains vocsplit/."
        )
    shot_data = _read_json(support_json)

    class_support: Dict[int, Dict[str, Any]] = {}
    support_manifest: Dict[str, Any] = {}
    for offset, class_name in enumerate(novel_classes):
        cat_id = novel_cat_ids[offset]
        class_cats = [c for c in categories if int(c["id"]) == cat_id]
        support = build_support_pool_from_shot_json(
            shot_data,
            class_names=[class_name],
            images_root=images_root,
            categories=class_cats,
            category_id=cat_id,
            k_shot=k_shot,
            image_id_start=1_000_000 + offset * 10_000,
            ann_id_start=1_000_000 + offset * 10_000,
        )
        class_support[cat_id] = support
        support_manifest[class_name] = {
            "category_id": cat_id,
            "support_json": str(support_json),
            "n_support_images": len(support["images"]),
            "n_support_annotations": len(support["annotations"]),
        }

    manifest = {
        "benchmark": "fsod_vfm_pascal",
        "split": int(split),
        "k_shot": int(k_shot),
        "support_seed": int(support_seed),
        "support_json": str(support_json),
        "novel_classes": novel_classes,
        "novel_category_ids": novel_cat_ids,
        "benchmark_root": str(benchmark_root),
        "n_test_images": len(test_gt["images"]),
        "n_test_annotations": len(test_gt["annotations"]),
        "class_support": support_manifest,
        "source": "https://github.com/Intellindust-AI-Lab/FSOD-VFM",
    }
    return class_support, test_gt, manifest


def iter_fsod_vfm_pascal_benchmark_jobs(
    *,
    splits: Sequence[int],
    k_shots: Sequence[int],
) -> List[dict]:
    jobs: List[dict] = []
    for split in splits:
        for k_shot in k_shots:
            jobs.append({"split": int(split), "k_shot": int(k_shot)})
    return jobs
