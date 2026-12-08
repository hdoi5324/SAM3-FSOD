"""Unit tests for fsod_eval split / K-shot sample / aggregate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fsod_eval.aggregate import (
    aggregate_episode_metrics,
    append_summary_csv_row,
    write_aggregate_json,
)
from fsod_eval.fsdet_splits import (
    FSDET_PASCAL_NOVEL,
    build_fsdet_class_support_coco,
    fsdet_shot_file_path,
    parse_voc_object_bbox,
    read_fsdet_shot_image_paths,
    resolve_fsdet_image_path,
    voc_annotation_xml_path,
)
from fsod_eval.fsod_vfm_splits import (
    FSOD_VFM_PASCAL_NOVEL,
    build_support_pool_from_shot_json,
    pascal_support_json_path,
)
from fsod_eval.merge_predictions import (
    apply_merge_top_k_coco,
    compute_ios,
    nms_merge_coco_annotations,
    soft_merge_instances,
    top_k_instances,
)
from fsod_eval.metrics import evaluate_predictions
from fsod_eval.sample_support import sample_k_shot_support
from fsod_eval.splits import (
    filter_coco_by_category_ids,
    split_support_pool_and_test,
    subset_coco_by_image_ids,
)


def _toy_coco(n_images: int = 10, anns_per_image: int = 2) -> dict:
    images = []
    anns = []
    ann_id = 1
    for i in range(1, n_images + 1):
        images.append(
            {"id": i, "width": 100, "height": 100, "file_name": f"img_{i}.jpg"}
        )
        for j in range(anns_per_image):
            anns.append(
                {
                    "id": ann_id,
                    "image_id": i,
                    "category_id": 1 if j % 2 == 0 else 2,
                    "bbox": [10.0, 10.0, 20.0, 20.0],
                    "area": 400.0,
                    "iscrowd": 0,
                    "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]],
                }
            )
            ann_id += 1
    return {
        "info": {},
        "licenses": [],
        "categories": [
            {"id": 1, "name": "a", "supercategory": ""},
            {"id": 2, "name": "b", "supercategory": ""},
        ],
        "images": images,
        "annotations": anns,
    }


def test_split_drops_images_with_maskless_annotations():
    coco = _toy_coco(n_images=6, anns_per_image=1)
    # Image 3: empty segmentation list; image 4: missing field.
    for ann in coco["annotations"]:
        if int(ann["image_id"]) == 3:
            ann["segmentation"] = []
        if int(ann["image_id"]) == 4:
            ann.pop("segmentation", None)

    support, test, manifest = split_support_pool_and_test(
        coco, support_image_frac=0.5, split_seed=0
    )
    kept_ids = {int(i["id"]) for i in support["images"]} | {
        int(i["id"]) for i in test["images"]
    }
    assert 3 not in kept_ids and 4 not in kept_ids
    assert all(
        a.get("segmentation") for a in support["annotations"] + test["annotations"]
    )
    assert manifest["require_segmentation"] is True
    assert manifest["segmentation_filter"]["n_images_dropped_missing_segmentation"] == 2


def test_split_is_image_disjoint():
    coco = _toy_coco()
    support, test, manifest = split_support_pool_and_test(
        coco, support_image_frac=0.3, split_seed=0
    )
    s_ids = {int(i["id"]) for i in support["images"]}
    t_ids = {int(i["id"]) for i in test["images"]}
    assert not (s_ids & t_ids)
    assert s_ids | t_ids == {int(i["id"]) for i in coco["images"]}
    assert manifest["n_support_images"] == len(s_ids)
    assert manifest["n_test_images"] == len(t_ids)


def test_split_disjoint_with_multilabel_images():
    """Regression: multi-category images must not land in both splits."""
    coco = _toy_coco(n_images=10, anns_per_image=2)
    for seed in range(20):
        support, test, _ = split_support_pool_and_test(
            coco, support_image_frac=0.3, split_seed=seed
        )
        s_ids = {int(i["id"]) for i in support["images"]}
        t_ids = {int(i["id"]) for i in test["images"]}
        assert not (s_ids & t_ids), f"overlap at seed={seed}: {s_ids & t_ids}"


def test_filter_coco_by_category_ids():
    coco = _toy_coco(n_images=4, anns_per_image=2)
    filtered = filter_coco_by_category_ids(coco, [1])
    assert {int(c["id"]) for c in filtered["categories"]} == {1}
    assert all(int(a["category_id"]) == 1 for a in filtered["annotations"])
    assert len(filtered["annotations"]) == 4
    assert len(filtered["images"]) == 4


def test_filtered_negative_images_are_kept_in_test():
    coco = _toy_coco(n_images=4, anns_per_image=1)
    # Images 3 and 4 contain only another category and become target negatives.
    for ann in coco["annotations"]:
        if int(ann["image_id"]) in {3, 4}:
            ann["category_id"] = 2

    filtered = filter_coco_by_category_ids(coco, [1])
    assert {int(img["id"]) for img in filtered["images"]} == {1, 2, 3, 4}
    assert {int(ann["image_id"]) for ann in filtered["annotations"]} == {1, 2}

    support, test, manifest = split_support_pool_and_test(
        filtered, support_image_frac=0.5, split_seed=0
    )
    support_ids = {int(img["id"]) for img in support["images"]}
    test_ids = {int(img["id"]) for img in test["images"]}
    assert {3, 4} <= test_ids
    assert not ({3, 4} & support_ids)
    assert manifest["n_test_negative_images"] == 2
    assert not [
        ann for ann in test["annotations"] if int(ann["image_id"]) in {3, 4}
    ]


def test_prediction_on_negative_test_image_counts_as_false_positive():
    coco = _toy_coco(n_images=2, anns_per_image=1)
    coco["categories"] = [coco["categories"][0]]
    coco["annotations"] = [coco["annotations"][0]]
    gt_ann = coco["annotations"][0]
    true_positive = {
        **gt_ann,
        "id": 101,
        "score": 0.5,
    }
    false_positive = {
        **gt_ann,
        "id": 102,
        "image_id": 2,
        "score": 0.9,
    }
    predictions = {
        "images": coco["images"],
        "categories": coco["categories"],
        "annotations": [false_positive, true_positive],
    }

    metrics = evaluate_predictions(coco, predictions, iou_types=["bbox"])
    assert metrics["bbox"]["stats"]["AP"] < 1.0


def test_split_reproducible():
    coco = _toy_coco()
    a = split_support_pool_and_test(coco, support_image_frac=0.4, split_seed=7)
    b = split_support_pool_and_test(coco, support_image_frac=0.4, split_seed=7)
    assert a[2]["support_image_ids"] == b[2]["support_image_ids"]


def test_sample_k_shot_reproducible_and_capped():
    coco = _toy_coco()
    support, _, _ = split_support_pool_and_test(coco, support_image_frac=0.5, split_seed=0)
    s1, ids1 = sample_k_shot_support(support, k_shot=2, seed=42)
    s2, ids2 = sample_k_shot_support(support, k_shot=2, seed=42)
    assert ids1 == ids2
    assert len(s1["annotations"]) == len(ids1)
    # 2 cats × up to 2 shots
    assert len(s1["annotations"]) <= 4
    by_cat = {}
    for ann in s1["annotations"]:
        by_cat[ann["category_id"]] = by_cat.get(ann["category_id"], 0) + 1
    assert all(v <= 2 for v in by_cat.values())


def test_subset_coco_by_image_ids():
    coco = _toy_coco(n_images=4)
    sub = subset_coco_by_image_ids(coco, {1, 3})
    assert {int(i["id"]) for i in sub["images"]} == {1, 3}
    assert all(int(a["image_id"]) in {1, 3} for a in sub["annotations"])


def test_aggregate_episode_metrics(tmp_path: Path):
    paths = []
    for i, ap in enumerate([0.2, 0.4, 0.6]):
        p = tmp_path / f"m{i}.json"
        p.write_text(
            '{"bbox": {"stats": {"AP": %s, "AP50": 0.5, "AP75": 0.1}}}' % ap,
            encoding="utf-8",
        )
        paths.append(p)
    agg = aggregate_episode_metrics(paths, iou_types=["bbox"])
    assert agg["n_episodes"] == 3
    assert abs(agg["by_iou_type"]["bbox"]["AP"]["mean"] - 0.4) < 1e-9
    out = tmp_path / "agg.json"
    write_aggregate_json(agg, out)
    assert out.is_file()


def test_aggregate_episode_metrics_includes_ar_by_default(tmp_path: Path):
    paths = []
    for ar100 in (0.8, 0.9, 1.0):
        p = tmp_path / f"m{ar100}.json"
        p.write_text(
            json.dumps(
                {
                    "bbox": {
                        "stats": {
                            "AP": 0.5,
                            "AP50": 0.6,
                            "AP75": 0.4,
                            "AR1": 0.1,
                            "AR10": 0.7,
                            "AR100": ar100,
                            "ARs": -1.0,
                            "ARm": 0.75,
                            "ARl": 0.95,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        paths.append(p)

    agg = aggregate_episode_metrics(paths, iou_types=["bbox"])
    block = agg["by_iou_type"]["bbox"]
    assert abs(block["AR100"]["mean"] - 0.9) < 1e-9
    assert abs(block["AR10"]["mean"] - 0.7) < 1e-9


def test_append_summary_csv_row_includes_ar_columns(tmp_path: Path):
    aggregate = {
        "n_episodes": 2,
        "by_iou_type": {
            "bbox": {
                "AP": {"mean": 0.5, "std": 0.1},
                "AP50": {"mean": 0.6, "std": 0.1},
                "AP75": {"mean": 0.4, "std": 0.1},
                "AR100": {"mean": 0.9, "std": 0.05},
            }
        },
    }
    csv_path = tmp_path / "summary.csv"
    append_summary_csv_row(
        csv_path,
        method="method_a",
        k_shot=5,
        aggregate=aggregate,
        iou_types=["bbox"],
        stat_keys=["AP", "AP50", "AP75", "AR100"],
    )
    header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert "bbox_AR100_mean" in header
    assert "bbox_AR100_std" in header


def test_evaluate_predictions_fixed_threshold():
    coco = _toy_coco(n_images=2, anns_per_image=1)
    coco["categories"] = [coco["categories"][0]]
    coco["annotations"] = [coco["annotations"][0]]
    gt_ann = coco["annotations"][0]
    pred = {**gt_ann, "id": 101, "score": 0.95}
    predictions = {
        "images": coco["images"],
        "categories": coco["categories"],
        "annotations": [pred],
    }

    metrics = evaluate_predictions(
        coco,
        predictions,
        iou_types=["bbox"],
        fixed_threshold_eval=True,
        fixed_threshold_conf=0.5,
        iou_threshold_for_counts=0.5,
    )
    ft = metrics["bbox"]["fixed_threshold"]
    assert ft["tp"] == 1
    assert ft["fp"] == 0
    assert ft["fn"] == 0
    assert ft["precision"] == 1.0
    assert ft["recall"] == 1.0


def test_aggregate_fixed_threshold_metrics(tmp_path: Path):
    paths = []
    for i, (p, r) in enumerate([(0.8, 0.6), (1.0, 0.5), (0.6, 0.7)]):
        payload = {
            "bbox": {
                "stats": {"AP": 0.5, "AP50": 0.5, "AP75": 0.1},
                "fixed_threshold": {"precision": p, "recall": r, "f1": 0.5},
            }
        }
        path = tmp_path / f"m{i}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths.append(path)

    agg = aggregate_episode_metrics(
        paths, iou_types=["bbox"], include_fixed_threshold=True
    )
    ft = agg["by_iou_type"]["bbox"]["fixed_threshold"]
    assert abs(ft["precision"]["mean"] - 0.8) < 1e-9
    assert abs(ft["recall"]["mean"] - 0.6) < 1e-9


def test_fsdet_shot_file_path():
    root = Path("/data/vocsplit")
    assert fsdet_shot_file_path(root, class_name="bird", k_shot=5, support_seed=0) == (
        root / "box_5shot_bird_train.txt"
    )
    assert fsdet_shot_file_path(root, class_name="bird", k_shot=5, support_seed=3) == (
        root / "seed3" / "box_5shot_bird_train.txt"
    )


def test_read_fsdet_shot_image_paths(tmp_path: Path):
    shot = tmp_path / "box_1shot_bird_train.txt"
    shot.write_text(
        "datasets/VOC2007/JPEGImages/003614.jpg\n\n",
        encoding="utf-8",
    )
    assert read_fsdet_shot_image_paths(shot) == ["datasets/VOC2007/JPEGImages/003614.jpg"]


def test_resolve_fsdet_image_path(tmp_path: Path):
    img = tmp_path / "PascalVOC" / "VOC2007" / "JPEGImages" / "003614.jpg"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"x")
    resolved = resolve_fsdet_image_path(
        tmp_path, "datasets/VOC2007/JPEGImages/003614.jpg"
    )
    assert resolved == img


def test_parse_voc_object_bbox(tmp_path: Path):
    xml_path = tmp_path / "003614.xml"
    xml_path.write_text(
        """<annotation>
  <object><name>bird</name><bndbox>
    <xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>40</ymax>
  </bndbox></object>
</annotation>""",
        encoding="utf-8",
    )
    assert parse_voc_object_bbox(xml_path, "bird") == [10.0, 20.0, 20.0, 20.0]


def test_voc_annotation_xml_path():
    img = Path("/data/PascalVOC/VOC2007/JPEGImages/003614.jpg")
    assert voc_annotation_xml_path(img) == Path(
        "/data/PascalVOC/VOC2007/Annotations/003614.xml"
    )


def test_build_fsdet_class_support_coco(tmp_path: Path):
    images_root = tmp_path / "benchmarks"
    img = images_root / "PascalVOC" / "VOC2007" / "JPEGImages" / "003614.jpg"
    xml = images_root / "PascalVOC" / "VOC2007" / "Annotations" / "003614.xml"
    img.parent.mkdir(parents=True)
    xml.parent.mkdir(parents=True)
    img.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
        b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc"
        b"\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    xml.write_text(
        """<annotation><object><name>bird</name><bndbox>
    <xmin>1</xmin><ymin>2</ymin><xmax>11</xmax><ymax>12</ymax>
  </bndbox></object></annotation>""",
        encoding="utf-8",
    )
    shot = tmp_path / "box_1shot_bird_train.txt"
    shot.write_text("datasets/VOC2007/JPEGImages/003614.jpg\n", encoding="utf-8")
    support = build_fsdet_class_support_coco(
        class_name="bird",
        category_id=3,
        categories=[{"id": 3, "name": "bird", "supercategory": ""}],
        images_root=images_root,
        shot_file=shot,
        k_shot=1,
    )
    assert len(support["images"]) == 1
    assert support["annotations"][0]["bbox"] == [1.0, 2.0, 10.0, 10.0]


def test_nms_merge_coco_annotations_class_aware_keeps_different_categories():
    anns = [
        {
            "image_id": 1,
            "category_id": 1,
            "score": 0.9,
            "bbox": [0.0, 0.0, 10.0, 10.0],
            "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]],
        },
        {
            "image_id": 1,
            "category_id": 2,
            "score": 0.8,
            "bbox": [1.0, 1.0, 10.0, 10.0],
            "segmentation": [[1, 1, 11, 1, 11, 11, 1, 11]],
        },
    ]
    merged = nms_merge_coco_annotations(anns, iou_threshold=0.5)
    assert len(merged) == 2
    assert {a["category_id"] for a in merged} == {1, 2}


def test_nms_merge_coco_annotations_class_agnostic_suppresses_different_categories():
    anns = [
        {
            "image_id": 1,
            "category_id": 1,
            "score": 0.9,
            "bbox": [0.0, 0.0, 10.0, 10.0],
            "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]],
        },
        {
            "image_id": 1,
            "category_id": 2,
            "score": 0.8,
            "bbox": [1.0, 1.0, 10.0, 10.0],
            "segmentation": [[1, 1, 11, 1, 11, 11, 1, 11]],
        },
    ]
    merged = nms_merge_coco_annotations(anns, iou_threshold=0.5, class_agnostic=True)
    assert len(merged) == 1
    assert merged[0]["category_id"] == 1
    assert merged[0]["score"] == 0.9


def test_parse_merge_evaluate_cfg_class_agnostic():
    from fsod_eval.cli import _parse_merge_evaluate_cfg

    cfg = _parse_merge_evaluate_cfg({"merge_method": "nms", "merge_class_agnostic": True})
    assert cfg["merge_class_agnostic"] is True
    ignored = _parse_merge_evaluate_cfg(
        {"merge_method": "soft_merge", "merge_class_agnostic": True}
    )
    assert ignored["merge_class_agnostic"] is False
    default = _parse_merge_evaluate_cfg({})
    assert default["merge_class_agnostic"] is False


def test_parse_dino_cfg_journal_defaults():
    from fsod_eval.cli import _parse_dino_cfg

    # No dino block anywhere -> journal method (enabled, alpha=0.5).
    cfg = _parse_dino_cfg({})
    assert cfg["dino_enable"] is True
    assert cfg["dino_score_alpha"] == 0.5
    assert cfg["dinov2_name"] == "dinov2_vitl14"


def test_parse_dino_cfg_method_block_and_evaluate_override():
    from fsod_eval.cli import _parse_dino_cfg

    method = {"dino": {"score_alpha": 0.25, "model": "dinov2_vitl14"}}
    assert _parse_dino_cfg(method)["dino_score_alpha"] == 0.25
    # Episodic --set evaluate.dino_score_alpha=1.0 recovers SAM3-only ranking.
    assert _parse_dino_cfg(method, {"dino_score_alpha": 1.0})["dino_score_alpha"] == 1.0
    assert _parse_dino_cfg({"dino": {"enabled": False}})["dino_enable"] is False
    with pytest.raises(ValueError):
        _parse_dino_cfg({"dino": {"score_alpha": 1.5}})


def test_norm_geometry_mask_polygon_and_bbox():
    import numpy as np

    from fsod_eval.dino_prototypes import norm_geometry_mask

    poly = norm_geometry_mask(
        width=10, height=10, polygon=[(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]
    )
    assert poly.sum() > 20
    assert poly[9, 9] == 0
    bbox = norm_geometry_mask(width=10, height=10, bbox=(0.5, 0.5, 0.5, 0.5))
    assert bbox[9, 9] == 1
    assert bbox[0, 0] == 0


def test_support_ann_to_mask_polygon_and_bbox_fallback():
    from fsod_eval.dino_prototypes import support_ann_to_mask

    ann = {
        "bbox": [0.0, 0.0, 10.0, 10.0],
        "segmentation": [[0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0]],
    }
    poly_mask = support_ann_to_mask(ann, height=10, width=10, prefer_polygon=True)
    assert poly_mask.shape == (10, 10)
    assert poly_mask[:4, :4].sum() == 16
    assert poly_mask[6:, 6:].sum() == 0

    bbox_mask = support_ann_to_mask(ann, height=10, width=10, prefer_polygon=False)
    assert bbox_mask.sum() == 100


def test_build_prototypes_from_exemplar_dict(monkeypatch):
    import torch
    from PIL import Image

    import fsod_eval.dino_prototypes as dp

    def fake_feats(model, pil, *, device, target_long_side):
        return torch.ones(1, 4, 2, 2)

    monkeypatch.setattr(dp, "get_dinov2_features", fake_feats)
    exemplars = {
        7: {
            "img1": [
                [(0.0, 0.0, 0.5, 0.5)],  # bboxes
                [(0.25, 0.25)],  # points
                [],
                [],
                [[(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)]],  # polygons
                [],
            ]
        }
    }
    proto, labels = dp.build_prototypes_from_exemplar_dict(
        exemplars,
        object(),
        device="cpu",
        image_loader=lambda key: Image.new("RGB", (10, 10)),
    )
    assert labels == [7]
    assert proto.shape == (4, 1)
    assert float(proto.norm()) == pytest.approx(1.0, abs=1e-5)


def test_fuse_sam3_dino_score_alpha_half_is_journal_default():
    import inspect

    from fsod_eval import infer_episode
    from fsod_eval.dino_prototypes import fuse_sam3_dino_score

    assert fuse_sam3_dino_score(0.8, 0.4) == pytest.approx(0.6)
    assert fuse_sam3_dino_score(0.8, 0.4, alpha=1.0) == pytest.approx(0.8)
    sig = inspect.signature(infer_episode.run_episode_inference)
    assert sig.parameters["dino_score_alpha"].default == 0.5


def test_nms_merge_coco_annotations_same_class_keeps_higher_score():
    anns = [
        {
            "image_id": 1,
            "category_id": 1,
            "score": 0.9,
            "bbox": [0.0, 0.0, 10.0, 10.0],
            "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]],
        },
        {
            "image_id": 1,
            "category_id": 1,
            "score": 0.8,
            "bbox": [1.0, 1.0, 10.0, 10.0],
            "segmentation": [[1, 1, 11, 1, 11, 11, 1, 11]],
        },
    ]
    merged = nms_merge_coco_annotations(anns, iou_threshold=0.5)
    assert len(merged) == 1
    assert merged[0]["category_id"] == 1
    assert merged[0]["score"] == 0.9


def test_soft_merge_decays_overlapping_same_class_scores():
    import torch

    high = torch.zeros(8, 8)
    high[1:6, 1:6] = 1.0
    low = torch.zeros(8, 8)
    low[2:7, 2:7] = 1.0
    masks = torch.stack([high, low], dim=0)
    scores = torch.tensor([0.9, 0.8])
    labels = torch.tensor([1, 1])
    out_masks, out_scores, out_labels = soft_merge_instances(
        masks, scores, labels, score_decay_power=0.5
    )
    assert out_masks.shape[0] == 2
    assert out_scores[0].item() == pytest.approx(0.9)
    assert out_scores[1].item() < 0.8
    assert set(out_labels.tolist()) == {1}


def test_soft_merge_no_cross_class_decay():
    import torch

    a = torch.zeros(8, 8)
    a[1:6, 1:6] = 1.0
    b = torch.zeros(8, 8)
    b[2:7, 2:7] = 1.0
    masks = torch.stack([a, b], dim=0)
    scores = torch.tensor([0.9, 0.8])
    labels = torch.tensor([1, 2])
    _, out_scores, _ = soft_merge_instances(masks, scores, labels, score_decay_power=0.5)
    assert out_scores[0].item() == pytest.approx(0.9)
    assert out_scores[1].item() == pytest.approx(0.8)


def test_semantic_soft_merge_identical_features_matches_geometric():
    import torch

    high = torch.zeros(8, 8)
    high[1:6, 1:6] = 1.0
    low = torch.zeros(8, 8)
    low[2:7, 2:7] = 1.0
    masks = torch.stack([high, low], dim=0)
    scores = torch.tensor([0.9, 0.8])
    labels = torch.tensor([1, 1])
    feats = torch.ones(2, 4)
    feats = feats / feats.norm(dim=-1, keepdim=True)

    _, geo_scores, _ = soft_merge_instances(
        masks, scores, labels, score_decay_power=0.5, use_semantic=False
    )
    _, sem_scores, _ = soft_merge_instances(
        masks,
        scores,
        labels,
        score_decay_power=0.5,
        features=feats,
        use_semantic=True,
    )
    assert sem_scores.tolist() == pytest.approx(geo_scores.tolist(), abs=1e-5)


def test_semantic_soft_merge_orthogonal_features_no_decay():
    import torch

    high = torch.zeros(8, 8)
    high[1:6, 1:6] = 1.0
    low = torch.zeros(8, 8)
    low[2:7, 2:7] = 1.0
    masks = torch.stack([high, low], dim=0)
    scores = torch.tensor([0.9, 0.8])
    labels = torch.tensor([1, 1])
    feats = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    _, out_scores, _ = soft_merge_instances(
        masks,
        scores,
        labels,
        score_decay_power=0.5,
        features=feats,
        use_semantic=True,
    )
    assert out_scores[0].item() == pytest.approx(0.9)
    assert out_scores[1].item() == pytest.approx(0.8)


def test_compute_ios_semantic_requires_obj_sim():
    import torch

    masks = torch.zeros(2, 4, 4)
    masks[0, 0:2, 0:2] = 1.0
    masks[1, 1:3, 1:3] = 1.0
    labels = torch.tensor([1, 1])
    with pytest.raises(ValueError, match="obj_sim"):
        compute_ios(masks > 0, labels, use_semantic=True, obj_sim=None)


def test_top_k_instances_and_coco():
    import torch

    masks = torch.zeros(5, 4, 4)
    scores = torch.tensor([0.1, 0.5, 0.9, 0.2, 0.7])
    labels = torch.tensor([1, 1, 1, 1, 1])
    m, s, lab = top_k_instances(masks, scores, labels, top_k=2)
    assert m.shape[0] == 2
    assert s.tolist() == pytest.approx([0.9, 0.7])

    anns = [
        {"id": i, "image_id": 1, "category_id": 1, "score": float(sc), "bbox": [0, 0, 1, 1]}
        for i, sc in enumerate([0.1, 0.5, 0.9, 0.2, 0.7], start=1)
    ]
    kept = apply_merge_top_k_coco(anns, top_k=2)
    assert len(kept) == 2
    assert [a["score"] for a in kept] == pytest.approx([0.9, 0.7])
    assert [a["id"] for a in kept] == [1, 2]


def test_fsdet_pascal_novel_splits():
    for split, classes in FSDET_PASCAL_NOVEL.items():
        assert len(classes) == 5, split
    all_novel = {c for classes in FSDET_PASCAL_NOVEL.values() for c in classes}
    assert len(all_novel) == 11


def test_maybe_cap_test_images():
    from fsod_eval.cli import _maybe_cap_test_images

    coco = _toy_coco(n_images=10)
    assert _maybe_cap_test_images(coco, None) is coco
    capped = _maybe_cap_test_images(coco, 3)
    assert [int(i["id"]) for i in capped["images"]] == [1, 2, 3]
    assert {int(a["image_id"]) for a in capped["annotations"]} == {1, 2, 3}


def test_ensure_integer_coco_ids_remaps_string_ids():
    from fsod_eval.splits import ensure_integer_coco_ids

    coco = {
        "images": [
            {"id": "ffe05a10", "file_name": "a.jpg", "width": 1, "height": 1},
            {"id": "ad95ba9f", "file_name": "b.jpg", "width": 1, "height": 1},
        ],
        "annotations": [
            {"id": "annA", "image_id": "ffe05a10", "category_id": 1, "bbox": [0, 0, 1, 1]},
            {"id": "annB", "image_id": "ad95ba9f", "category_id": 2, "bbox": [0, 0, 1, 1]},
        ],
        "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
    }
    out = ensure_integer_coco_ids(coco)
    assert all(isinstance(img["id"], int) for img in out["images"])
    assert all(isinstance(a["id"], int) and isinstance(a["image_id"], int) for a in out["annotations"])
    id_by_file = {img["file_name"]: img["id"] for img in out["images"]}
    assert {a["image_id"] for a in out["annotations"]} == set(id_by_file.values())
    # Idempotent on already-integer COCOs.
    assert ensure_integer_coco_ids(out) is out


def test_maybe_cap_test_images_after_string_id_remap():
    from fsod_eval.cli import _maybe_cap_test_images
    from fsod_eval.splits import ensure_integer_coco_ids

    coco = ensure_integer_coco_ids(
        {
            "images": [
                {"id": f"img{i}", "file_name": f"{i}.jpg", "width": 1, "height": 1}
                for i in range(5)
            ],
            "annotations": [
                {"id": f"a{i}", "image_id": f"img{i}", "category_id": 1, "bbox": [0, 0, 1, 1]}
                for i in range(5)
            ],
            "categories": [{"id": 1, "name": "c"}],
        }
    )
    capped = _maybe_cap_test_images(coco, 2)
    assert len(capped["images"]) == 2
    assert len(capped["annotations"]) == 2


def test_fsod_vfm_pascal_novel_splits():
    for split, classes in FSOD_VFM_PASCAL_NOVEL.items():
        assert len(classes) == 5, split
    # Same class sets as FsDet (order differs).
    for split in (1, 2, 3):
        assert set(FSOD_VFM_PASCAL_NOVEL[split]) == set(FSDET_PASCAL_NOVEL[split])


def test_pascal_support_json_path():
    root = Path("/data/PascalVOC")
    assert pascal_support_json_path(root, split=1, k_shot=5, seed=33) == (
        root / "vocsplit" / "split1" / "5shot_seed33.json"
    )


def test_build_support_pool_from_shot_json(tmp_path: Path):
    shot = {
        "bird": [
            {
                "image": "support/bird.jpg",
                "bbox": [10.0, 10.0, 20.0, 20.0],
            }
        ]
    }
    img_path = tmp_path / "support" / "bird.jpg"
    img_path.parent.mkdir(parents=True)
    img_path.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
        b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc"
        b"\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    pool = build_support_pool_from_shot_json(
        shot,
        class_names=["bird"],
        images_root=tmp_path,
        categories=[{"id": 3, "name": "bird", "supercategory": ""}],
        category_id=3,
        k_shot=1,
    )
    assert len(pool["images"]) == 1
    assert len(pool["annotations"]) == 1
    assert pool["annotations"][0]["category_id"] == 3
    assert pool["annotations"][0]["bbox"] == [10.0, 10.0, 20.0, 20.0]
