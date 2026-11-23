"""Merge FSOD predictions with class-aware box NMS or soft-merge (geometric/semantic)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
import torchvision.ops as ops


def _ann_xyxy(ann: Mapping[str, Any]) -> list[float] | None:
    bbox = ann.get("bbox")
    if not bbox or len(bbox) != 4:
        return None
    x, y, w, h = (float(v) for v in bbox)
    if w <= 0.0 or h <= 0.0:
        return None
    return [x, y, x + w, y + h]


def nms_merge_coco_annotations(
    annotations: Sequence[Mapping[str, Any]],
    *,
    iou_threshold: float = 0.5,
    class_agnostic: bool = False,
) -> List[Dict[str, Any]]:
    """Box NMS over annotations (typically one image).

    Default is class-aware (``batched_nms`` with ``category_id`` as idxs).
    Set ``class_agnostic=True`` to use plain ``torchvision.ops.nms``.

    Uses COCO ``bbox`` (xywh → xyxy). Keeps original annotation fields
    (including segmentation) for survivors.
    """
    boxes: list[list[float]] = []
    scores: list[float] = []
    idxs: list[int] = []
    valid: list[Mapping[str, Any]] = []
    for ann in annotations:
        xyxy = _ann_xyxy(ann)
        if xyxy is None:
            continue
        boxes.append(xyxy)
        scores.append(float(ann.get("score", 0.0)))
        idxs.append(int(ann.get("category_id", 0)))
        valid.append(ann)

    if not valid:
        return []

    boxes_t = torch.tensor(boxes, dtype=torch.float32)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    if class_agnostic:
        keep = ops.nms(boxes_t, scores_t, float(iou_threshold))
    else:
        keep = ops.batched_nms(
            boxes_t,
            scores_t,
            torch.tensor(idxs, dtype=torch.int64),
            float(iou_threshold),
        )

    out: List[Dict[str, Any]] = []
    for new_id, idx in enumerate(keep.tolist(), start=1):
        ann = dict(valid[idx])
        ann["id"] = new_id
        out.append(ann)
    return out


def nms_merge_predictions_by_image(
    predictions: Mapping[str, Any],
    *,
    iou_threshold: float = 0.5,
    class_agnostic: bool = False,
) -> List[Dict[str, Any]]:
    """Apply NMS independently per image_id."""
    by_image: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for ann in predictions.get("annotations", []):
        by_image[int(ann["image_id"])].append(ann)

    merged: List[Dict[str, Any]] = []
    next_id = 1
    for _img_id in sorted(by_image):
        image_anns = nms_merge_coco_annotations(
            by_image[_img_id],
            iou_threshold=iou_threshold,
            class_agnostic=class_agnostic,
        )
        for ann in image_anns:
            ann = dict(ann)
            ann["id"] = next_id
            merged.append(ann)
            next_id += 1
    return merged


def _downsample_masks_for_ios(
    masks_binary: torch.Tensor,
    *,
    max_side: int = 256,
    batch_size: int = 64,
) -> torch.Tensor:
    """Downsample binary masks for IoS to keep soft-merge memory bounded.

    Uses adaptive max-pool so foreground presence is preserved. Processes in
    batches to avoid a full-resolution float32 copy of all masks at once.
    """
    if masks_binary.ndim != 3:
        raise ValueError(f"masks_binary must be [N,H,W], got {tuple(masks_binary.shape)}")
    n, h, w = (int(x) for x in masks_binary.shape)
    if n == 0 or max(h, w) <= int(max_side):
        return masks_binary.bool()

    scale = max(h, w) / float(max_side)
    nh = max(1, int(round(h / scale)))
    nw = max(1, int(round(w / scale)))
    out = torch.empty((n, nh, nw), dtype=torch.bool, device=masks_binary.device)
    for start in range(0, n, int(batch_size)):
        end = min(n, start + int(batch_size))
        chunk = masks_binary[start:end].to(dtype=torch.float32).unsqueeze(1)
        pooled = torch.nn.functional.adaptive_max_pool2d(chunk, output_size=(nh, nw))
        out[start:end] = pooled.squeeze(1) > 0.5
        del chunk, pooled
    return out


def compute_ios(
    masks_binary: torch.Tensor,
    labels: torch.Tensor,
    *,
    rank_score: bool = True,
    obj_sim: torch.Tensor | None = None,
    use_semantic: bool = False,
) -> torch.Tensor:
    """Per-instance intersection-over-self within each label.

    Port of NTTT ``_compute_semantic_ios``. When ``use_semantic=True``, geometric
    IoS is multiplied by pairwise ``obj_sim`` before the per-row max.
    When ``rank_score=True``, instances must already be sorted by score
    descending so ``tril`` only lets lower-score masks see higher-score peers.

    Converts masks to float32 **per class** (not all-N at once) to avoid OOM when
    multiclass soft-merge concatenates thousands of full-res masks.
    """
    if masks_binary.ndim != 3:
        raise ValueError(f"masks_binary must be [N,H,W], got {tuple(masks_binary.shape)}")
    n_masks = int(masks_binary.shape[0])
    if n_masks == 0:
        return torch.zeros((0,), device=masks_binary.device, dtype=torch.float32)

    if use_semantic:
        if obj_sim is None:
            raise ValueError("compute_ios(use_semantic=True) requires obj_sim [N,N]")
        if obj_sim.shape != (n_masks, n_masks):
            raise ValueError(
                f"obj_sim must be [{n_masks},{n_masks}], got {tuple(obj_sim.shape)}"
            )

    labels = labels.reshape(-1).to(device=masks_binary.device)
    ios = torch.zeros((n_masks,), device=masks_binary.device, dtype=torch.float32)
    sim = (
        None
        if obj_sim is None
        else obj_sim.to(device=masks_binary.device, dtype=torch.float32)
    )

    for cat in labels.unique():
        select = labels == cat
        idxs = select.nonzero(as_tuple=False).view(-1)
        n_cat = int(idxs.numel())
        if n_cat == 0:
            continue
        # Per-class float flatten only — avoids N×H×W float32 peak for all classes.
        _masks = masks_binary[idxs].reshape(n_cat, -1).to(dtype=torch.float32)
        pos_num = _masks.sum(dim=-1).clamp(min=1e-6)
        inter_num = _masks @ _masks.t()
        inter_num.fill_diagonal_(0.0)
        if rank_score:
            inter_num = torch.tril(inter_num, diagonal=0)
        _ios = inter_num / pos_num[:, None]
        if use_semantic:
            assert sim is not None
            _obj_sim = sim[idxs][:, idxs]
            _ios = _ios * _obj_sim
        ios[idxs] = _ios.max(dim=-1)[0]
        del _masks, inter_num, _ios
    return ios


def soft_merge_instances(
    masks: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    score_decay_power: float = 0.5,
    features: torch.Tensor | None = None,
    use_semantic: bool = False,
    ios_max_side: int = 256,
    top_k: int | None = None,
    max_masks: int | None = 1000,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decay scores by mask IoS (optionally × feature cosine).

    Before IoS, optionally keep only the top-``max_masks`` by score (default 1000)
    to bound memory on dense multiclass images. IoS is class-aware and computed
    one class at a time on downsampled masks. If ``top_k`` is set, only that many
    full-res masks are gathered after score decay.
    """
    if masks.ndim != 3:
        raise ValueError(f"masks must be [N,H,W], got {tuple(masks.shape)}")
    n = int(masks.shape[0])
    if n == 0:
        empty_scores = scores.reshape(-1)[:0].to(dtype=torch.float32)
        empty_labels = labels.reshape(-1)[:0].to(dtype=torch.long)
        return masks, empty_scores, empty_labels

    if use_semantic:
        if features is None:
            raise ValueError(
                "soft_merge_instances(use_semantic=True) requires features [N,C]"
            )
        if int(features.shape[0]) != n:
            raise ValueError(
                f"features first dim must match N={n}, got {tuple(features.shape)}"
            )

    scores_1d = scores.reshape(-1).to(dtype=torch.float32)
    labels_1d = labels.reshape(-1).to(dtype=torch.long)
    # Pre-cap candidates before IoS (e.g. 2329/3122 → 1000 on DIOR multiclass).
    if max_masks is not None and n > int(max_masks):
        pre = torch.argsort(scores_1d, descending=True)[: int(max_masks)]
        masks = masks[pre]
        scores_1d = scores_1d[pre]
        labels_1d = labels_1d[pre]
        if features is not None:
            features = features[pre]
        n = int(masks.shape[0])

    order = torch.argsort(scores_1d, descending=True)
    scores_s = scores_1d[order]
    labels_s = labels_1d[order]
    feats_s = None if features is None else features[order].to(dtype=torch.float32)

    ios = torch.zeros((n,), dtype=torch.float32, device=scores_s.device)
    for cat in labels_s.unique():
        select = labels_s == cat
        idxs = select.nonzero(as_tuple=False).view(-1)
        n_cat = int(idxs.numel())
        if n_cat == 0:
            continue
        # Gather only this class's full-res masks (bounded by max_masks_per_class).
        sub = masks[order[idxs]] > 0
        sub_small = _downsample_masks_for_ios(sub, max_side=int(ios_max_side), batch_size=16)
        del sub
        obj_sim_sub = None
        if use_semantic:
            assert feats_s is not None
            fsub = feats_s[idxs]
            obj_sim_sub = (fsub @ fsub.t()).clamp(min=0.0)
        # Labels are uniform within the subset; pass zeros for indexing into subset.
        sub_labels = torch.zeros((n_cat,), dtype=torch.long, device=labels_s.device)
        ios[idxs] = compute_ios(
            sub_small,
            sub_labels,
            rank_score=True,
            obj_sim=obj_sim_sub,
            use_semantic=use_semantic,
        )
        del sub_small, obj_sim_sub

    scores_s = scores_s * torch.pow((1.0 - ios).clamp(min=0.0), float(score_decay_power))
    del ios

    if top_k is not None and int(top_k) < n:
        keep = torch.argsort(scores_s, descending=True)[: int(top_k)]
        order = order[keep]
        scores_s = scores_s[keep]
        labels_s = labels_s[keep]

    masks_s = masks[order]
    return masks_s, scores_s, labels_s


def top_k_instances(
    masks: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep up to ``top_k`` instances by score descending."""
    n = int(masks.shape[0]) if masks.ndim >= 1 else 0
    if n == 0:
        scores_1d = scores.reshape(-1)[:0].to(dtype=torch.float32)
        labels_1d = labels.reshape(-1)[:0].to(dtype=torch.long)
        return masks, scores_1d, labels_1d

    scores_1d = scores.reshape(-1).to(dtype=torch.float32)
    labels_1d = labels.reshape(-1).to(dtype=torch.long)
    k = min(int(top_k), n)
    if k >= n:
        order = torch.argsort(scores_1d, descending=True)
        return masks[order], scores_1d[order], labels_1d[order]

    order = torch.argsort(scores_1d, descending=True)[:k]
    return masks[order], scores_1d[order], labels_1d[order]


def apply_merge_top_k_coco(
    annotations: Sequence[Mapping[str, Any]],
    *,
    top_k: int,
) -> List[Dict[str, Any]]:
    """Keep top-``top_k`` COCO annotations by score; re-id from 1."""
    if not annotations:
        return []
    ranked = sorted(
        annotations,
        key=lambda a: float(a.get("score", 0.0)),
        reverse=True,
    )
    kept = ranked[: max(0, int(top_k))]
    out: List[Dict[str, Any]] = []
    for new_id, ann in enumerate(kept, start=1):
        row = dict(ann)
        row["id"] = new_id
        out.append(row)
    return out
