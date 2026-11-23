"""FsDet / TFA PASCAL VOC few-shot splits (canonical vocsplit shot files)."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from PIL import Image

from fsod_eval.splits import filter_coco_by_category_ids

# Novel classes per split (FsDet builtin_meta / Kang et al. VOC FSOD).
FSDET_PASCAL_NOVEL: Dict[int, List[str]] = {
    1: ["bird", "bus", "cow", "motorbike", "sofa"],
    2: ["aeroplane", "bottle", "cow", "horse", "sofa"],
    3: ["boat", "cat", "motorbike", "sheep", "sofa"],
}

VOC_CLASS_NAMES: List[str] = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


def _name_to_category_id(coco_gt: Dict[str, Any], class_name: str) -> int:
    aliases = {
        "sofa": "couch",
        "motorbike": "motorcycle",
        "aeroplane": "airplane",
        "tv": "tv",
        "tvmonitor": "tv",
    }
    wanted = {class_name, aliases.get(class_name, class_name)}
    for cat in coco_gt.get("categories", []):
        if cat.get("name") in wanted:
            return int(cat["id"])
    raise KeyError(f"Category {class_name!r} not found in COCO categories")


def fsdet_shot_file_path(
    vocsplit_root: Path,
    *,
    class_name: str,
    k_shot: int,
    support_seed: int = 0,
) -> Path:
    """Return path to ``box_{k}shot_{class}_train.txt`` (seed 0 = canonical root files)."""
    fname = f"box_{int(k_shot)}shot_{class_name}_train.txt"
    if int(support_seed) == 0:
        return vocsplit_root / fname
    return vocsplit_root / f"seed{int(support_seed)}" / fname


def resolve_fsdet_image_path(images_root: Path, rel_path: str) -> Path:
    """
    Map FsDet shot line ``datasets/VOC2007/JPEGImages/003614.jpg`` to on-disk PascalVOC path.
    """
    rel = rel_path.replace("\\", "/").strip()
    if rel.startswith("datasets/"):
        rel = rel[len("datasets/") :]
    candidates = [
        images_root / "PascalVOC" / rel,
        images_root / rel,
        images_root / Path(rel).name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not resolve FsDet image {rel_path!r} under images_root={images_root}"
    )


def voc_annotation_xml_path(image_path: Path) -> Path:
    """``.../VOC2007/JPEGImages/003614.jpg`` -> ``.../VOC2007/Annotations/003614.xml``."""
    parts = list(image_path.parts)
    try:
        jidx = parts.index("JPEGImages")
        parts[jidx] = "Annotations"
        parts[-1] = f"{image_path.stem}.xml"
        return Path(*parts)
    except ValueError:
        return image_path.parent.parent / "Annotations" / f"{image_path.stem}.xml"


def parse_voc_object_bbox(xml_path: Path, class_name: str) -> List[float]:
    """Return ``[x, y, w, h]`` for the first VOC object named ``class_name``."""
    root = ET.parse(xml_path).getroot()
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is None or name_el.text != class_name:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = float(box.findtext("xmin", "0"))
        ymin = float(box.findtext("ymin", "0"))
        xmax = float(box.findtext("xmax", "0"))
        ymax = float(box.findtext("ymax", "0"))
        return [xmin, ymin, max(1.0, xmax - xmin), max(1.0, ymax - ymin)]
    raise ValueError(f"No {class_name!r} object in VOC XML {xml_path}")


def read_fsdet_shot_image_paths(shot_file: Path) -> List[str]:
    if not shot_file.is_file():
        raise FileNotFoundError(f"FsDet shot file not found: {shot_file}")
    lines = shot_file.read_text(encoding="utf-8").strip().splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def build_fsdet_class_support_coco(
    *,
    class_name: str,
    category_id: int,
    categories: Sequence[dict],
    images_root: Path,
    shot_file: Path,
    k_shot: int,
    image_id_start: int = 1_000_000,
    ann_id_start: int = 1_000_000,
) -> Dict[str, Any]:
    """Build a single-class COCO support set from one FsDet vocsplit shot file."""
    rel_paths = read_fsdet_shot_image_paths(shot_file)
    selected = rel_paths[: int(k_shot)]
    if not selected:
        raise ValueError(f"Shot file {shot_file} is empty")
    if len(selected) < int(k_shot):
        print(
            f"[fsod_eval] FsDet shot file {shot_file.name} has {len(rel_paths)} lines; "
            f"using {len(selected)} support image(s) for k_shot={k_shot}"
        )

    images: List[dict] = []
    annotations: List[dict] = []
    image_id = int(image_id_start)
    ann_id = int(ann_id_start)

    for rel_path in selected:
        img_path = resolve_fsdet_image_path(images_root, rel_path)
        xml_path = voc_annotation_xml_path(img_path)
        bbox = parse_voc_object_bbox(xml_path, class_name)
        with Image.open(img_path) as im:
            width, height = im.size

        try:
            file_name = str(img_path.relative_to(images_root))
        except ValueError:
            file_name = str(img_path)

        images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": int(width),
                "height": int(height),
            }
        )
        annotations.append(
            {
                "id": ann_id,
                "image_id": image_id,
                "category_id": int(category_id),
                "bbox": bbox,
                "area": float(bbox[2] * bbox[3]),
                "iscrowd": 0,
                "segmentation": [],
            }
        )
        image_id += 1
        ann_id += 1

    return {
        "info": {"description": f"FsDet {k_shot}-shot support for {class_name}"},
        "licenses": [],
        "categories": copy.deepcopy(list(categories)),
        "images": images,
        "annotations": annotations,
    }


def build_fsdet_pascal_split(
    coco_gt: Dict[str, Any],
    *,
    split: int,
    images_root: Path,
    vocsplit_root: Path,
    k_shot: int,
    support_seed: int = 0,
) -> tuple[Dict[int, Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """
    Return (class_support_by_cat_id, test_gt, manifest) for one FsDet PASCAL split.

    ``test_gt`` keeps all VOC07-test images but only novel-class annotations.
    Support exemplars come from FsDet ``box_{k}shot_{class}_train.txt`` files.
    """
    novel_classes = list(FSDET_PASCAL_NOVEL[int(split)])
    novel_cat_ids = [_name_to_category_id(coco_gt, name) for name in novel_classes]
    test_gt = filter_coco_by_category_ids(coco_gt, novel_cat_ids)
    categories = copy.deepcopy(list(test_gt.get("categories", [])))

    class_support: Dict[int, Dict[str, Any]] = {}
    support_manifest: Dict[str, Any] = {}
    for offset, class_name in enumerate(novel_classes):
        cat_id = novel_cat_ids[offset]
        shot_file = fsdet_shot_file_path(
            vocsplit_root,
            class_name=class_name,
            k_shot=k_shot,
            support_seed=support_seed,
        )
        class_cats = [c for c in categories if int(c["id"]) == cat_id]
        support = build_fsdet_class_support_coco(
            class_name=class_name,
            category_id=cat_id,
            categories=class_cats,
            images_root=images_root,
            shot_file=shot_file,
            k_shot=k_shot,
            image_id_start=1_000_000 + offset * 10_000,
            ann_id_start=1_000_000 + offset * 10_000,
        )
        class_support[cat_id] = support
        support_manifest[class_name] = {
            "category_id": cat_id,
            "shot_file": str(shot_file),
            "n_support_images": len(support["images"]),
        }

    manifest = {
        "benchmark": "fsdet_pascal",
        "split": int(split),
        "k_shot": int(k_shot),
        "support_seed": int(support_seed),
        "novel_classes": novel_classes,
        "novel_category_ids": novel_cat_ids,
        "vocsplit_root": str(vocsplit_root),
        "n_test_images": len(test_gt["images"]),
        "n_test_annotations": len(test_gt["annotations"]),
        "class_support": support_manifest,
    }
    return class_support, test_gt, manifest


def iter_fsdet_pascal_benchmark_jobs(
    *,
    splits: Sequence[int],
    k_shots: Sequence[int],
) -> List[dict]:
    jobs: List[dict] = []
    for split in splits:
        for k_shot in k_shots:
            jobs.append({"split": int(split), "k_shot": int(k_shot)})
    return jobs
