"""Run one FSOD episode: support exemplars → SAM3 on test images → COCO predictions."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Sequence, Tuple

import torch

from coco_eval.io import write_coco_json
from fsod_eval.dino_prototypes import (
    build_prototypes_from_support_coco,
    get_dinov2_features,
    load_dinov2,
    score_masks_against_prototypes,
)
from fsod_eval.merge_predictions import (
    apply_merge_top_k_coco,
    nms_merge_coco_annotations,
    soft_merge_instances,
    top_k_instances,
)
from sam3_exemplar.detect import (
    Sam3ExemplarDetector,
    SupportGeometry,
    masks_scores_to_coco_annotations,
    resolve_image_path,
)
from sam3_exemplar.images import load_image
from tqdm.auto import tqdm

MergeMethod = Literal["nms", "soft_merge"]


def _resolve_dino_device(
    sam3_device: str,
    dino_device: str | None = None,
) -> str:
    """Pick DINO device. Default ``auto`` follows the SAM3 device."""
    if dino_device is not None and str(dino_device).strip().lower() not in (
        "",
        "auto",
    ):
        return str(dino_device)
    return str(sam3_device)


def _dino_staged_on_cuda(dino_dev: str, sam3_device: str) -> bool:
    """True when DINO runs on CUDA but weights must leave GPU during SAM3 forward."""
    return (
        str(dino_dev).startswith("cuda")
        and str(sam3_device).startswith("cuda")
    )


def _release_dino_gpu(dino_model: torch.nn.Module | None) -> None:
    """Move DINO off GPU and clear cache so SAM3 detect has headroom."""
    if dino_model is None:
        return
    try:
        dino_model.to("cpu")
    except Exception:
        pass
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stage_dino_on_gpu(
    dino_model: torch.nn.Module | None,
    *,
    dino_dev: str,
    sam3_device: str,
) -> None:
    if not _dino_staged_on_cuda(dino_dev, sam3_device) or dino_model is None:
        return
    dino_model.to(dino_dev)


def _stage_dino_off_gpu(
    dino_model: torch.nn.Module | None,
    *,
    dino_dev: str,
    sam3_device: str,
) -> None:
    if not _dino_staged_on_cuda(dino_dev, sam3_device):
        return
    _release_dino_gpu(dino_model)


def _prefer_polygon_for_geometry(support_geometry: SupportGeometry) -> bool:
    """Whether support DINO pooling should prefer GT polygons over bbox fill."""
    g = str(support_geometry).lower().strip()
    return g in ("auto", "polygon", "polygon_from_bbox", "polygon_from_bbox_and_box")


def _merge_support_cocos_for_dino(
    class_support_cocos: Mapping[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Combine per-class support COCOs into one dict for prototype building."""
    images: dict[int, dict] = {}
    anns: list[dict] = []
    cats: dict[int, dict] = {}
    for _cid, coco in class_support_cocos.items():
        for im in coco.get("images", []):
            images[int(im["id"])] = im
        for c in coco.get("categories", []):
            cats[int(c["id"])] = c
        anns.extend(list(coco.get("annotations", [])))
    return {
        "images": list(images.values()),
        "annotations": anns,
        "categories": list(cats.values()),
    }


def _filter_by_score(
    masks: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    score_thresh: float,
    features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if masks.shape[0] == 0:
        empty_s = scores.reshape(-1)[:0]
        empty_l = labels.reshape(-1)[:0]
        empty_f = None if features is None else features[:0]
        return masks, empty_s, empty_l, empty_f
    scores_1d = scores.reshape(-1).to(dtype=torch.float32)
    labels_1d = labels.reshape(-1).to(dtype=torch.long)
    keep = scores_1d >= float(score_thresh)
    feats_f = None if features is None else features[keep]
    return masks[keep], scores_1d[keep], labels_1d[keep], feats_f


def _align_mask_spatial_sizes(
    mask_list: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Nearest-resize masks to the first non-empty spatial size if they differ."""
    if not mask_list:
        return mask_list
    ref_hw = None
    for m in mask_list:
        if m.ndim == 3 and m.shape[0] > 0:
            ref_hw = (int(m.shape[-2]), int(m.shape[-1]))
            break
    if ref_hw is None:
        return mask_list
    out: list[torch.Tensor] = []
    for m in mask_list:
        if m.ndim != 3 or m.shape[0] == 0:
            out.append(m)
            continue
        if (int(m.shape[-2]), int(m.shape[-1])) == ref_hw:
            out.append(m)
            continue
        # [N,H,W] → [N,1,H,W] for interpolate
        resized = torch.nn.functional.interpolate(
            m.unsqueeze(1).to(dtype=torch.float32),
            size=ref_hw,
            mode="nearest",
        ).squeeze(1)
        out.append(resized)
    return out


def _masks_labels_to_coco(
    masks: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    image_id: int,
    image_width: int,
    image_height: int,
    start_ann_id: int,
    dino_cosine_rows: Sequence[Dict[str, float]] | None = None,
    dino_score_alpha: float = 0.5,
) -> List[Dict[str, Any]]:
    """Polygonize merged instances; one ``masks_scores_to_coco_annotations`` call per label."""
    if masks.shape[0] == 0:
        return []
    scores_1d = scores.reshape(-1).to(dtype=torch.float32)
    labels_1d = labels.reshape(-1).to(dtype=torch.long)
    anns: List[Dict[str, Any]] = []
    next_id = int(start_ann_id)
    # Global indices so dino rows stay aligned when slicing by label.
    all_idx = torch.arange(labels_1d.numel(), device=labels_1d.device)
    for cat in sorted(int(c) for c in labels_1d.unique().tolist()):
        sel = labels_1d == cat
        sel_idx = all_idx[sel].tolist()
        rows = None
        if dino_cosine_rows is not None:
            rows = [dino_cosine_rows[i] for i in sel_idx]
        new_anns = masks_scores_to_coco_annotations(
            masks[sel],
            scores_1d[sel],
            image_id=image_id,
            category_id=cat,
            image_width=image_width,
            image_height=image_height,
            score_thresh=0.0,
            start_ann_id=next_id,
            dino_cosine_rows=rows,
            dino_score_alpha=float(dino_score_alpha),
        )
        anns.extend(new_anns)
        next_id += len(new_anns)
    return anns


def _merge_image_instances(
    masks: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    merge_method: MergeMethod,
    merge_nms_iou: float,
    merge_top_k: int,
    soft_merge_power: float,
    soft_merge_semantic: bool = False,
    soft_merge_max_masks: int = 1000,
    merge_class_agnostic: bool = False,
    features: torch.Tensor | None = None,
    image_id: int,
    image_width: int,
    image_height: int,
    confidence_threshold: float,
    start_ann_id: int,
    dino_feat_map: torch.Tensor | None = None,
    dino_proto_feat: torch.Tensor | None = None,
    dino_proto_cls: Sequence[int] | None = None,
    dino_score_alpha: float = 0.5,
) -> List[Dict[str, Any]]:
    """Filter by confidence, then soft-merge or box NMS, then top-k → COCO anns."""
    masks_f, scores_f, labels_f, feats_f = _filter_by_score(
        masks,
        scores,
        labels,
        score_thresh=confidence_threshold,
        features=features,
    )
    if masks_f.shape[0] == 0:
        return []

    method = str(merge_method).lower().strip()
    use_semantic = bool(soft_merge_semantic) and method == "soft_merge"
    if use_semantic and feats_f is None:
        raise ValueError(
            "soft_merge_semantic=True requires detection features; "
            "call detect(..., return_obj_features=True)"
        )

    def _dino_rows_for(masks_t: torch.Tensor) -> list[dict[str, float]] | None:
        if (
            dino_feat_map is None
            or dino_proto_feat is None
            or dino_proto_cls is None
            or masks_t.shape[0] == 0
        ):
            return None
        _, rows = score_masks_against_prototypes(
            dino_feat_map,
            masks_t,
            dino_proto_feat,
            list(dino_proto_cls),
        )
        return rows

    if method == "soft_merge":
        masks_m, scores_m, labels_m = soft_merge_instances(
            masks_f,
            scores_f,
            labels_f,
            score_decay_power=float(soft_merge_power),
            features=feats_f,
            use_semantic=use_semantic,
            top_k=int(merge_top_k),
            max_masks=int(soft_merge_max_masks),
        )
        return _masks_labels_to_coco(
            masks_m,
            scores_m,
            labels_m,
            image_id=image_id,
            image_width=image_width,
            image_height=image_height,
            start_ann_id=start_ann_id,
            dino_cosine_rows=_dino_rows_for(masks_m),
            dino_score_alpha=float(dino_score_alpha),
        )

    if method != "nms":
        raise ValueError(f"Unknown merge_method={merge_method!r}; expected 'nms' or 'soft_merge'")

    # NMS path: polygonize first (needs bboxes), then box NMS + top-k.
    anns = _masks_labels_to_coco(
        masks_f,
        scores_f,
        labels_f,
        image_id=image_id,
        image_width=image_width,
        image_height=image_height,
        start_ann_id=1,
        dino_cosine_rows=_dino_rows_for(masks_f),
        dino_score_alpha=float(dino_score_alpha),
    )
    # NMS ranks by current ``score`` (fused when alpha!=1). Keep sam3_score/dino fields.
    merged = nms_merge_coco_annotations(
        anns,
        iou_threshold=float(merge_nms_iou),
        class_agnostic=bool(merge_class_agnostic),
    )
    merged = apply_merge_top_k_coco(merged, top_k=int(merge_top_k))
    out: List[Dict[str, Any]] = []
    for offset, ann in enumerate(merged):
        row = dict(ann)
        row["id"] = int(start_ann_id) + offset
        out.append(row)
    return out


def run_episode_inference(
    *,
    support_coco: Dict[str, Any],
    test_gt: Dict[str, Any],
    method_config: Dict[str, Any],
    images_dir: Path | None,
    output_predictions_path: Path,
    category_id: int | None = None,
    support_geometry: SupportGeometry = "auto",
    merge_method: MergeMethod = "nms",
    merge_nms_iou: float = 0.5,
    merge_class_agnostic: bool = False,
    merge_top_k: int = 100,
    soft_merge_power: float = 0.5,
    soft_merge_semantic: bool = False,
    soft_merge_max_masks: int = 1000,
    progress_desc: str | None = None,
    dino_enable: bool = True,
    dino_score_alpha: float = 0.5,
    dinov2_name: str = "dinov2_vitl14",
    dino_long_side: int = 630,
    dino_device: str | None = None,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    Encode exemplars from ``support_coco`` and detect on ``test_gt`` images.

    Writes ``predictions_coco.json`` (images/categories from test_gt + predicted anns).
    Applies per-image merge (``merge_method``: box NMS or soft-merge
    on masks; optional SAM3-feature semantic IoS) then ``merge_top_k``.
    NMS is class-aware unless ``merge_class_agnostic`` is True.

    When ``dino_enable`` is True, builds DINOv2 class prototypes from support
    (same time as exemplar encode), scores each detection mask, and writes
    ``sam3_score`` / ``dino_cosine`` fields. COCO ``score`` uses
    ``alpha * sam3 + (1-alpha) * dino_cosine_pred`` (``dino_score_alpha``;
    default 0.5 is the journal method — set 1.0 for SAM3-only ranking).

    ``support_geometry``: ``auto`` (prefer polygon), ``polygon``, ``bbox``,
    ``polygon_from_bbox`` (SAM3 box→mask→polygon before encode), or
    ``polygon_from_bbox_and_box`` (same lift, keep bbox + polygon points).

    Returns ``(predictions, timing)`` where ``timing`` has wall-clock seconds for
    support encoding and per-image detection (tqdm shows ETA during the test loop).
    """
    if category_id is None:
        cats = {int(a["category_id"]) for a in support_coco.get("annotations", [])}
        if len(cats) != 1:
            raise ValueError(
                "Multi-category episodic inference needs explicit category_id or "
                f"single-class support; found categories={sorted(cats)}"
            )
        category_id = next(iter(cats))

    need_features = bool(soft_merge_semantic) and str(merge_method).lower().strip() == "soft_merge"

    t0 = time.perf_counter()
    detector = Sam3ExemplarDetector(method_config)
    debug_dir = None
    if support_geometry in ("polygon_from_bbox", "polygon_from_bbox_and_box"):
        debug_dir = Path(output_predictions_path).parent / "polygon_from_bbox_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
    detector.encode_from_coco_support(
        support_coco,
        images_dir=images_dir,
        support_geometry=support_geometry,
        debug_dir=debug_dir,
    )
    encode_seconds = time.perf_counter() - t0
    confidence_threshold = detector.confidence_threshold

    dino_model = None
    dino_proto_feat = None
    dino_proto_cls: list[int] | None = None
    dino_dev = _resolve_dino_device(detector.device, dino_device)
    t_dino0 = time.perf_counter()
    if dino_enable:
        dino_model, _ = load_dinov2(device=dino_dev, model_name=dinov2_name)
        dino_proto_feat, dino_proto_cls = build_prototypes_from_support_coco(
            support_coco,
            images_dir,
            dino_model,
            device=dino_dev,
            target_long_side=int(dino_long_side),
            prefer_polygon=_prefer_polygon_for_geometry(support_geometry),
        )
        dino_proto_feat = dino_proto_feat.detach().cpu()
        _stage_dino_off_gpu(
            dino_model,
            dino_dev=dino_dev,
            sam3_device=detector.device,
        )
    dino_proto_seconds = time.perf_counter() - t_dino0

    pred_anns: List[Dict[str, Any]] = []
    next_id = 1
    images = list(test_gt.get("images", []))
    t_det0 = time.perf_counter()
    for img in tqdm(
        images,
        desc=progress_desc or "test images",
        unit="img",
        leave=True,
    ):
        img_id = int(img["id"])
        w, h = int(img["width"]), int(img["height"])
        path = resolve_image_path(img["file_name"], images_dir)
        pil = load_image(str(path))
        result = detector.detect(pil, return_obj_features=need_features)
        if result.masks.shape[0] == 0:
            continue
        n = int(result.masks.shape[0])
        labels = torch.full((n,), int(category_id), dtype=torch.long)
        dino_feat_map = None
        if dino_model is not None and dino_proto_feat is not None:
            _stage_dino_on_gpu(
                dino_model,
                dino_dev=dino_dev,
                sam3_device=detector.device,
            )
            dino_feat_map = get_dinov2_features(
                dino_model,
                pil,
                device=dino_dev,
                target_long_side=int(dino_long_side),
            )
            _stage_dino_off_gpu(
                dino_model,
                dino_dev=dino_dev,
                sam3_device=detector.device,
            )
        new_anns = _merge_image_instances(
            result.masks,
            result.scores,
            labels,
            merge_method=merge_method,
            merge_nms_iou=merge_nms_iou,
            merge_top_k=merge_top_k,
            soft_merge_power=soft_merge_power,
            soft_merge_semantic=soft_merge_semantic,
            soft_merge_max_masks=soft_merge_max_masks,
            merge_class_agnostic=merge_class_agnostic,
            features=result.features,
            image_id=img_id,
            image_width=w,
            image_height=h,
            confidence_threshold=confidence_threshold,
            start_ann_id=next_id,
            dino_feat_map=dino_feat_map,
            dino_proto_feat=dino_proto_feat,
            dino_proto_cls=dino_proto_cls,
            dino_score_alpha=float(dino_score_alpha),
        )
        pred_anns.extend(new_anns)
        next_id += len(new_anns)
    detect_seconds = time.perf_counter() - t_det0

    info: Dict[str, Any] = {"description": "fsod_eval episode predictions"}
    if dino_enable:
        info["dino_score_fusion"] = {
            "formula": "additive",
            "alpha": float(dino_score_alpha),
            "dinov2_name": str(dinov2_name),
            "dino_long_side": int(dino_long_side),
            "dino_device": str(dino_dev if dino_enable else "disabled"),
            "proto_class_ids": list(dino_proto_cls or []),
        }

    predictions = {
        "info": info,
        "licenses": [],
        "categories": copy.deepcopy(test_gt.get("categories", [])),
        "images": copy.deepcopy(test_gt.get("images", [])),
        "annotations": pred_anns,
    }
    write_coco_json(predictions, output_predictions_path)
    timing = {
        "n_test_images": float(len(images)),
        "encode_seconds": float(encode_seconds),
        "dino_proto_seconds": float(dino_proto_seconds),
        "detect_seconds": float(detect_seconds),
        "inference_seconds": float(encode_seconds + dino_proto_seconds + detect_seconds),
    }
    return predictions, timing


def run_multiclass_episode_inference(
    *,
    class_support_cocos: Mapping[int, Dict[str, Any]],
    test_gt: Dict[str, Any],
    method_config: Dict[str, Any],
    images_dir: Path | None,
    output_predictions_path: Path,
    support_geometry: SupportGeometry = "auto",
    merge_method: MergeMethod = "nms",
    merge_nms_iou: float = 0.5,
    merge_class_agnostic: bool = False,
    merge_top_k: int = 100,
    soft_merge_power: float = 0.5,
    soft_merge_semantic: bool = False,
    soft_merge_max_masks: int = 1000,
    progress_desc: str | None = None,
    dino_enable: bool = True,
    dino_score_alpha: float = 0.5,
    dinov2_name: str = "dinov2_vitl14",
    dino_long_side: int = 630,
    dino_device: str | None = None,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """
    Per-class exemplar detect on the test set, then per-image merge.

    ``class_support_cocos`` maps ``category_id`` -> single-class support COCO dict.

    Encodes each class support set once into a prompt bank, then runs all banks on
    each test image with a single image encoding per query. Merge is box NMS
    (class-aware unless ``merge_class_agnostic``) or soft-merge (optional SAM3-feature
    semantic IoS), then ``merge_top_k``.

    DINO prototype scoring mirrors ``run_episode_inference`` (see ``dino_enable`` /
    ``dino_score_alpha``).

    Returns ``(predictions, timing)``.
    """
    need_features = bool(soft_merge_semantic) and str(merge_method).lower().strip() == "soft_merge"

    t0 = time.perf_counter()
    detector = Sam3ExemplarDetector(method_config)
    confidence_threshold = detector.confidence_threshold

    prompts_by_category_id: Dict[int, list] = {}
    debug_root = None
    if support_geometry in ("polygon_from_bbox", "polygon_from_bbox_and_box"):
        debug_root = Path(output_predictions_path).parent / "polygon_from_bbox_debug"
        debug_root.mkdir(parents=True, exist_ok=True)
    for category_id, support_coco in class_support_cocos.items():
        cat_debug = (
            debug_root / f"cat{int(category_id)}" if debug_root is not None else None
        )
        prompts_by_category_id[int(category_id)] = detector.encode_from_coco_support(
            support_coco,
            images_dir=images_dir,
            support_geometry=support_geometry,
            debug_dir=cat_debug,
        )
    encode_seconds = time.perf_counter() - t0

    dino_model = None
    dino_proto_feat = None
    dino_proto_cls: list[int] | None = None
    dino_dev = _resolve_dino_device(detector.device, dino_device)
    t_dino0 = time.perf_counter()
    if dino_enable:
        dino_model, _ = load_dinov2(device=dino_dev, model_name=dinov2_name)
        merged_support = _merge_support_cocos_for_dino(class_support_cocos)
        dino_proto_feat, dino_proto_cls = build_prototypes_from_support_coco(
            merged_support,
            images_dir,
            dino_model,
            device=dino_dev,
            target_long_side=int(dino_long_side),
            prefer_polygon=_prefer_polygon_for_geometry(support_geometry),
        )
        dino_proto_feat = dino_proto_feat.detach().cpu()
        _stage_dino_off_gpu(
            dino_model,
            dino_dev=dino_dev,
            sam3_device=detector.device,
        )
    dino_proto_seconds = time.perf_counter() - t_dino0

    pred_anns: List[Dict[str, Any]] = []
    next_id = 1
    images = list(test_gt.get("images", []))
    t_det0 = time.perf_counter()
    for img in tqdm(
        images,
        desc=progress_desc or "test images",
        unit="img",
        leave=True,
    ):
        img_id = int(img["id"])
        w, h = int(img["width"]), int(img["height"])
        path = resolve_image_path(img["file_name"], images_dir)
        pil = load_image(str(path))
        results = detector.detect_with_prompt_bank(
            pil,
            prompts_by_category_id,
            return_obj_features=need_features,
        )

        mask_chunks: list[torch.Tensor] = []
        score_chunks: list[torch.Tensor] = []
        label_chunks: list[torch.Tensor] = []
        feat_chunks: list[torch.Tensor] = []
        for category_id, result in results.items():
            if result.masks.shape[0] == 0:
                continue
            n = int(result.masks.shape[0])
            mask_chunks.append(result.masks)
            score_chunks.append(result.scores.reshape(-1))
            label_chunks.append(
                torch.full((n,), int(category_id), dtype=torch.long)
            )
            if need_features:
                if result.features is None:
                    raise ValueError(
                        "soft_merge_semantic=True but detect returned no features "
                        f"for category_id={category_id}"
                    )
                feat_chunks.append(result.features)
        if not mask_chunks:
            continue

        mask_chunks = _align_mask_spatial_sizes(mask_chunks)
        masks = torch.cat(mask_chunks, dim=0)
        scores = torch.cat(score_chunks, dim=0)
        labels = torch.cat(label_chunks, dim=0)
        features = torch.cat(feat_chunks, dim=0) if feat_chunks else None

        dino_feat_map = None
        if dino_model is not None and dino_proto_feat is not None:
            _stage_dino_on_gpu(
                dino_model,
                dino_dev=dino_dev,
                sam3_device=detector.device,
            )
            dino_feat_map = get_dinov2_features(
                dino_model,
                pil,
                device=dino_dev,
                target_long_side=int(dino_long_side),
            )
            _stage_dino_off_gpu(
                dino_model,
                dino_dev=dino_dev,
                sam3_device=detector.device,
            )

        new_anns = _merge_image_instances(
            masks,
            scores,
            labels,
            merge_method=merge_method,
            merge_nms_iou=merge_nms_iou,
            merge_top_k=merge_top_k,
            soft_merge_power=soft_merge_power,
            soft_merge_semantic=soft_merge_semantic,
            soft_merge_max_masks=soft_merge_max_masks,
            merge_class_agnostic=merge_class_agnostic,
            features=features,
            image_id=img_id,
            image_width=w,
            image_height=h,
            confidence_threshold=confidence_threshold,
            start_ann_id=next_id,
            dino_feat_map=dino_feat_map,
            dino_proto_feat=dino_proto_feat,
            dino_proto_cls=dino_proto_cls,
            dino_score_alpha=float(dino_score_alpha),
        )
        del masks, scores, labels, features, mask_chunks, score_chunks, label_chunks, results
        pred_anns.extend(new_anns)
        next_id += len(new_anns)
    detect_seconds = time.perf_counter() - t_det0

    info: Dict[str, Any] = {"description": "fsod_eval multiclass episode predictions"}
    if dino_enable:
        info["dino_score_fusion"] = {
            "formula": "additive",
            "alpha": float(dino_score_alpha),
            "dinov2_name": str(dinov2_name),
            "dino_long_side": int(dino_long_side),
            "dino_device": str(dino_dev if dino_enable else "disabled"),
            "proto_class_ids": list(dino_proto_cls or []),
        }

    predictions = {
        "info": info,
        "licenses": [],
        "categories": copy.deepcopy(test_gt.get("categories", [])),
        "images": copy.deepcopy(test_gt.get("images", [])),
        "annotations": pred_anns,
    }
    write_coco_json(predictions, output_predictions_path)
    timing = {
        "n_test_images": float(len(images)),
        "encode_seconds": float(encode_seconds),
        "dino_proto_seconds": float(dino_proto_seconds),
        "detect_seconds": float(detect_seconds),
        "inference_seconds": float(encode_seconds + dino_proto_seconds + detect_seconds),
    }
    return predictions, timing
