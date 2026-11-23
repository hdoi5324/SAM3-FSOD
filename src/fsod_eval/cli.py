"""CLI for FsDet-style episodic few-shot evaluation of SAM3 exemplar configs."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from pprint import pprint
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml

from coco_eval.io import load_coco_json, write_coco_json
from fsod_eval.aggregate import (
    DEFAULT_AGGREGATE_STAT_KEYS,
    aggregate_episode_metrics,
    append_summary_csv_row,
    write_aggregate_json,
)
from fsod_eval.fsdet_splits import (
    build_fsdet_pascal_split,
    iter_fsdet_pascal_benchmark_jobs,
)
from fsod_eval.fsod_vfm_splits import (
    build_fsod_vfm_pascal_split,
    iter_fsod_vfm_pascal_benchmark_jobs,
)
from fsod_eval.infer_episode import run_episode_inference, run_multiclass_episode_inference
from fsod_eval.metrics import (
    evaluate_predictions,
    format_episode_summary_line,
    write_metrics_json,
    write_timing_json,
)
from fsod_eval.sample_support import sample_k_shot_support, split_support_coco_by_category
from fsod_eval.splits import (
    coco_has_maskless_annotations,
    drop_images_with_maskless_annotations,
    ensure_integer_coco_ids,
    filter_coco_by_category_ids,
    prefix_coco_image_file_names,
    split_support_pool_and_test,
    subset_coco_by_image_ids,
)
from fsod_eval.wandb_log import finish_wandb, log_aggregate, log_episode, maybe_init_wandb
from sam3_exemplar.cli_config import (
    coerce_str_list,
    load_config_file,
    parse_kv_override,
    set_by_dotted_key,
    unique_run_dir,
)


def _method_name(path: Path) -> str:
    return path.stem


def _resolve_stat_keys(evaluate: Dict[str, Any]) -> List[str]:
    raw = evaluate.get("stat_keys")
    if raw is None:
        return list(DEFAULT_AGGREGATE_STAT_KEYS)
    return [str(k) for k in raw]


def _maybe_cap_test_images(test_gt: Dict[str, Any], max_test_images: Any) -> Dict[str, Any]:
    """Keep at most ``max_test_images`` test images (sorted by id). No-op if unset."""
    if max_test_images is None:
        return test_gt
    keep_ids = sorted({int(img["id"]) for img in test_gt.get("images", [])})[: int(max_test_images)]
    capped = subset_coco_by_image_ids(test_gt, set(keep_ids))
    print(f"[fsod_eval] Capped test set to {len(keep_ids)} images (max_test_images)")
    return capped


def _resolve_method_config_path(method_cfg_path_str: str) -> Path:
    method_cfg_path = Path(method_cfg_path_str).expanduser()
    if not method_cfg_path.is_absolute():
        method_cfg_path = (Path.cwd() / method_cfg_path).resolve()
    return method_cfg_path


def _write_split_artifacts(
    split_dir: Path,
    support_pool: Dict[str, Any],
    test_gt: Dict[str, Any],
    manifest: Dict[str, Any],
) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    write_coco_json(support_pool, split_dir / "support_pool.json")
    write_coco_json(test_gt, split_dir / "test_gt.json")
    with (split_dir / "split_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def _ensure_fixed_split(
    support_pool: Dict[str, Any],
    test_gt: Dict[str, Any],
    split_dir: Path,
    *,
    resume: bool,
    source: Dict[str, Any],
    require_segmentation: bool = True,
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Persist pre-defined train/test COCOs under ``split/`` (same layout as random split)."""
    pool_path = split_dir / "support_pool.json"
    test_path = split_dir / "test_gt.json"
    manifest_path = split_dir / "split_manifest.json"
    if resume and pool_path.is_file() and test_path.is_file() and manifest_path.is_file():
        loaded_pool = load_coco_json(pool_path)
        loaded_test = load_coco_json(test_path)
        if require_segmentation and (
            coco_has_maskless_annotations(loaded_pool)
            or coco_has_maskless_annotations(loaded_test)
        ):
            print(
                "[fsod_eval] Existing fixed split still has mask-less annotations; "
                "rebuilding from source COCO files"
            )
        else:
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
            print(
                f"[fsod_eval] Resume: fixed support_pool={len(loaded_pool['images'])} imgs / "
                f"test={len(loaded_test['images'])} imgs"
            )
            return loaded_pool, loaded_test, manifest

    if require_segmentation:
        support_pool, pool_stats = drop_images_with_maskless_annotations(
            support_pool, log_prefix="[fsod_eval:support_pool]"
        )
        test_gt, test_stats = drop_images_with_maskless_annotations(
            test_gt, log_prefix="[fsod_eval:test_gt]"
        )
    else:
        pool_stats = {
            "n_images_dropped_missing_segmentation": 0,
            "n_annotations_on_dropped_images": 0,
            "n_maskless_annotations_seen": 0,
            "n_images_kept": len(support_pool.get("images", [])),
            "n_annotations_kept": len(support_pool.get("annotations", [])),
        }
        test_stats = {
            "n_images_dropped_missing_segmentation": 0,
            "n_annotations_on_dropped_images": 0,
            "n_maskless_annotations_seen": 0,
            "n_images_kept": len(test_gt.get("images", [])),
            "n_annotations_kept": len(test_gt.get("annotations", [])),
        }
        print(
            "[fsod_eval] Skipping segmentation filter "
            "(bbox-only support / evaluate.support_geometry in "
            "bbox|polygon_from_bbox|polygon_from_bbox_and_box)"
        )
    manifest = {
        "mode": "fixed_support_pool_and_test",
        "source": source,
        "require_segmentation": require_segmentation,
        "n_support_images": len(support_pool.get("images", [])),
        "n_test_images": len(test_gt.get("images", [])),
        "n_support_annotations": len(support_pool.get("annotations", [])),
        "n_test_annotations": len(test_gt.get("annotations", [])),
        "support_segmentation_filter": {
            k: v for k, v in pool_stats.items() if k != "dropped_image_ids"
        },
        "test_segmentation_filter": {
            k: v for k, v in test_stats.items() if k != "dropped_image_ids"
        },
    }
    _write_split_artifacts(split_dir, support_pool, test_gt, manifest)
    print(
        f"[fsod_eval] Fixed split: support_pool={manifest['n_support_images']} imgs / "
        f"{manifest['n_support_annotations']} anns; "
        f"test={manifest['n_test_images']} imgs / {manifest['n_test_annotations']} anns"
    )
    return support_pool, test_gt, manifest


def _ensure_split(
    coco_gt: Dict[str, Any],
    split_dir: Path,
    *,
    support_image_frac: float,
    split_seed: int,
    resume: bool,
    require_segmentation: bool = True,
) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    pool_path = split_dir / "support_pool.json"
    test_path = split_dir / "test_gt.json"
    manifest_path = split_dir / "split_manifest.json"
    if resume and pool_path.is_file() and test_path.is_file() and manifest_path.is_file():
        support_pool = load_coco_json(pool_path)
        test_gt = load_coco_json(test_path)
        if require_segmentation and (
            coco_has_maskless_annotations(support_pool)
            or coco_has_maskless_annotations(test_gt)
        ):
            print(
                f"[fsod_eval] Existing split under {split_dir} has annotations without "
                "segmentation; rebuilding split"
            )
        else:
            print(f"[fsod_eval] Reusing existing split under {split_dir}")
            return support_pool, test_gt, load_coco_json(manifest_path)

    support_pool, test_gt, manifest = split_support_pool_and_test(
        coco_gt,
        support_image_frac=support_image_frac,
        split_seed=split_seed,
        require_segmentation=require_segmentation,
    )
    split_dir.mkdir(parents=True, exist_ok=True)
    write_coco_json(support_pool, pool_path)
    write_coco_json(test_gt, test_path)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"[fsod_eval] Split: {manifest['n_support_images']} support images / "
        f"{manifest['n_test_images']} test images "
        f"({manifest['n_support_annotations']} / {manifest['n_test_annotations']} anns)"
    )
    return support_pool, test_gt, manifest


def _parse_merge_evaluate_cfg(evaluate: Mapping[str, Any]) -> Dict[str, Any]:
    """Read shared single-/multiclass merge knobs from ``evaluate``."""
    merge_method = str(evaluate.get("merge_method", "nms")).lower().strip()
    if merge_method not in ("nms", "soft_merge"):
        raise ValueError(
            f"evaluate.merge_method must be 'nms' or 'soft_merge', got {merge_method!r}"
        )
    soft_merge_semantic = bool(evaluate.get("soft_merge_semantic", False))
    if soft_merge_semantic and merge_method != "soft_merge":
        print(
            "[fsod_eval] Ignoring soft_merge_semantic=True because "
            f"merge_method={merge_method!r} (only applies to soft_merge)"
        )
        soft_merge_semantic = False
    merge_class_agnostic = bool(evaluate.get("merge_class_agnostic", False))
    if merge_class_agnostic and merge_method != "nms":
        print(
            "[fsod_eval] Ignoring merge_class_agnostic=True because "
            f"merge_method={merge_method!r} (only applies to nms)"
        )
        merge_class_agnostic = False
    return {
        "merge_method": merge_method,
        "merge_nms_iou": float(evaluate.get("merge_nms_iou", 0.5)),
        "merge_class_agnostic": merge_class_agnostic,
        "merge_top_k": int(evaluate.get("merge_top_k", 100)),
        "soft_merge_power": float(evaluate.get("soft_merge_power", 0.5)),
        "soft_merge_semantic": soft_merge_semantic,
        "soft_merge_max_masks": int(evaluate.get("soft_merge_max_masks", 1000)),
    }


def _parse_dino_cfg(
    method_cfg: Mapping[str, Any],
    evaluate: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Resolve DINOv2 prototype-refinement settings for an episode run.

    Canonical location is a ``dino:`` block in the *method* YAML::

        dino:
          enabled: true
          score_alpha: 0.5      # journal default; 1.0 = SAM3-only ranking
          model: dinov2_vitl14
          long_side: 630
          # device: auto        # follows the SAM3 device

    Legacy ``sam3.dino_*`` keys in the method config and ``evaluate.dino_*``
    keys in the episodic config (e.g. ``--set evaluate.dino_score_alpha=1.0``)
    override the method block. Missing settings fall back to the journal
    defaults (enabled, alpha=0.5), so SAM3-only runs must say so explicitly
    (``dino.enabled: false`` or ``score_alpha: 1.0``).
    """
    from fsod_eval.dino_prototypes import (
        DEFAULT_DINO_LONG_SIDE,
        DEFAULT_DINO_SCORE_ALPHA,
        DEFAULT_DINOV2_NAME,
    )

    dino_block: Mapping[str, Any] = {}
    if isinstance(method_cfg.get("dino"), Mapping):
        dino_block = method_cfg["dino"]  # type: ignore[assignment]
    sam3_block: Mapping[str, Any] = {}
    if isinstance(method_cfg.get("sam3"), Mapping):
        sam3_block = method_cfg["sam3"]  # type: ignore[assignment]
    ev: Mapping[str, Any] = evaluate or {}

    def _pick(*sources_keys: tuple[Mapping[str, Any], str], default: Any) -> Any:
        for src, key in sources_keys:
            if key in src and src[key] is not None:
                return src[key]
        return default

    cfg = {
        "dino_enable": bool(
            _pick(
                (ev, "dino_enable"),
                (ev, "dino_enabled"),
                (dino_block, "enabled"),
                (dino_block, "enable"),
                (sam3_block, "dino_enabled"),
                (sam3_block, "dino_enable"),
                default=True,
            )
        ),
        "dino_score_alpha": float(
            _pick(
                (ev, "dino_score_alpha"),
                (dino_block, "score_alpha"),
                (dino_block, "alpha"),
                (sam3_block, "dino_score_alpha"),
                default=DEFAULT_DINO_SCORE_ALPHA,
            )
        ),
        "dinov2_name": str(
            _pick(
                (ev, "dinov2_name"),
                (ev, "dino_model"),
                (dino_block, "model"),
                (dino_block, "dinov2_name"),
                (sam3_block, "dinov2_name"),
                default=DEFAULT_DINOV2_NAME,
            )
        ),
        "dino_long_side": int(
            _pick(
                (ev, "dino_long_side"),
                (dino_block, "long_side"),
                (dino_block, "dino_long_side"),
                (sam3_block, "dino_long_side"),
                default=DEFAULT_DINO_LONG_SIDE,
            )
        ),
        "dino_device": _pick(
            (ev, "dino_device"),
            (dino_block, "device"),
            (dino_block, "dino_device"),
            (sam3_block, "dino_device"),
            default=None,
        ),
    }
    if not 0.0 <= cfg["dino_score_alpha"] <= 1.0:
        raise ValueError(
            f"dino score_alpha must be in [0, 1], got {cfg['dino_score_alpha']}"
        )
    if cfg["dino_device"] is not None:
        cfg["dino_device"] = str(cfg["dino_device"])
    return cfg


def _format_dino_log(dino_cfg: Mapping[str, Any]) -> str:
    if not dino_cfg.get("dino_enable", True):
        return "dino=disabled"
    return (
        f"dino={dino_cfg.get('dinov2_name')}, "
        f"alpha={float(dino_cfg.get('dino_score_alpha', 0.5)):.2f}, "
        f"long_side={dino_cfg.get('dino_long_side')}, "
        f"device={dino_cfg.get('dino_device') or 'auto'}"
    )


def _format_merge_log(merge_cfg: Mapping[str, Any]) -> str:
    return (
        f"merge_method={merge_cfg['merge_method']}, "
        f"merge_nms_iou={merge_cfg['merge_nms_iou']}, "
        f"merge_class_agnostic={merge_cfg.get('merge_class_agnostic', False)}, "
        f"merge_top_k={merge_cfg['merge_top_k']}, "
        f"soft_merge_power={merge_cfg['soft_merge_power']}, "
        f"soft_merge_semantic={merge_cfg.get('soft_merge_semantic', False)}, "
        f"soft_merge_max_masks={merge_cfg.get('soft_merge_max_masks', 1000)}"
    )


def _run_method_episodes(
    *,
    method_cfg_path: Path,
    method_cfg: Dict[str, Any],
    out_root_path: Path,
    support_pool: Dict[str, Any],
    test_gt: Dict[str, Any],
    images_dir_path: Path | None,
    k_shots: Sequence[int],
    seeds: Sequence[int],
    iou_types: Sequence[str],
    stat_keys: Sequence[str],
    resume: bool,
    fixed_threshold_eval: bool,
    fixed_threshold_conf: float,
    iou_threshold_for_counts: float,
    wandb_cfg: Dict[str, Any],
    summary_csv: Path,
    support_geometry: str = "auto",
    merge_method: str = "nms",
    merge_nms_iou: float = 0.5,
    merge_class_agnostic: bool = False,
    merge_top_k: int = 100,
    soft_merge_power: float = 0.5,
    soft_merge_semantic: bool = False,
    soft_merge_max_masks: int = 1000,
    dino_cfg: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    method = _method_name(method_cfg_path)
    method_dir = out_root_path / method
    method_dir.mkdir(parents=True, exist_ok=True)
    if dino_cfg is None:
        dino_cfg = _parse_dino_cfg(method_cfg)

    wandb_run = maybe_init_wandb(
        {**wandb_cfg, "config": {"method": method, "method_config": str(method_cfg_path)}},
        run_name=f"{out_root_path.name}/{method}",
    )
    benchmark_rows: List[Dict[str, Any]] = []

    n_pool_cats = len(
        {int(a["category_id"]) for a in support_pool.get("annotations", [])}
    )
    multiclass = n_pool_cats > 1
    if soft_merge_semantic and merge_method != "soft_merge":
        print(
            "[fsod_eval] Ignoring soft_merge_semantic=True because "
            f"merge_method={merge_method!r} (only applies to soft_merge)"
        )
        soft_merge_semantic = False
    if merge_class_agnostic and merge_method != "nms":
        print(
            "[fsod_eval] Ignoring merge_class_agnostic=True because "
            f"merge_method={merge_method!r} (only applies to nms)"
        )
        merge_class_agnostic = False
    merge_cfg = {
        "merge_method": merge_method,
        "merge_nms_iou": merge_nms_iou,
        "merge_class_agnostic": merge_class_agnostic,
        "merge_top_k": merge_top_k,
        "soft_merge_power": soft_merge_power,
        "soft_merge_semantic": soft_merge_semantic,
        "soft_merge_max_masks": soft_merge_max_masks,
    }
    if multiclass:
        print(
            f"[fsod_eval] Multiclass episodic: {n_pool_cats} categories in support pool "
            f"(per-class K-shot + {_format_merge_log(merge_cfg)}; {_format_dino_log(dino_cfg)})"
        )
    else:
        print(
            f"[fsod_eval] Single-class episodic: "
            f"{_format_merge_log(merge_cfg)}; {_format_dino_log(dino_cfg)}"
        )

    for k_shot in k_shots:
        metric_paths: List[Path] = []
        for seed in seeds:
            ep_dir = method_dir / f"k{k_shot}" / f"seed{seed}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            preds_path = ep_dir / "predictions_coco.json"
            metrics_path = ep_dir / "metrics.json"
            support_path = ep_dir / "support.json"

            support, selected_ids = sample_k_shot_support(
                support_pool, k_shot=k_shot, seed=seed
            )
            write_coco_json(support, support_path)
            with (ep_dir / "selected_ann_ids.json").open("w", encoding="utf-8") as f:
                json.dump(selected_ids, f, indent=2)

            class_support_cocos = (
                split_support_coco_by_category(support) if multiclass else None
            )
            if class_support_cocos is not None:
                support_dir = ep_dir / "support"
                support_dir.mkdir(parents=True, exist_ok=True)
                for cat_id, cat_support in class_support_cocos.items():
                    write_coco_json(cat_support, support_dir / f"support_cat{cat_id}.json")

            with (ep_dir / "config_resolved.yaml").open("w", encoding="utf-8") as f:
                yaml.safe_dump(
                    {
                        "method_config": str(method_cfg_path),
                        "k_shot": k_shot,
                        "seed": seed,
                        "multiclass": multiclass,
                        **merge_cfg,
                        "dino": dict(dino_cfg),
                        "sam3": method_cfg.get("sam3", {}),
                    },
                    f,
                )

            if resume and preds_path.is_file():
                print(f"[fsod_eval] Resume: using existing {preds_path}")
                predictions = load_coco_json(preds_path)
                infer_timing: Dict[str, float] = {}
                t_ep0 = None
            else:
                t_ep0 = time.perf_counter()
                if class_support_cocos is not None:
                    predictions, infer_timing = run_multiclass_episode_inference(
                        class_support_cocos=class_support_cocos,
                        test_gt=test_gt,
                        method_config=method_cfg,
                        images_dir=images_dir_path,
                        output_predictions_path=preds_path,
                        support_geometry=support_geometry,  # type: ignore[arg-type]
                        merge_method=merge_method,  # type: ignore[arg-type]
                        merge_nms_iou=merge_nms_iou,
                        merge_class_agnostic=merge_class_agnostic,
                        merge_top_k=merge_top_k,
                        soft_merge_power=soft_merge_power,
                        soft_merge_semantic=soft_merge_semantic,
                        soft_merge_max_masks=soft_merge_max_masks,
                        progress_desc=f"{method} k{k_shot}/seed{seed}",
                        **dino_cfg,
                    )
                else:
                    predictions, infer_timing = run_episode_inference(
                        support_coco=support,
                        test_gt=test_gt,
                        method_config=method_cfg,
                        images_dir=images_dir_path,
                        output_predictions_path=preds_path,
                        support_geometry=support_geometry,  # type: ignore[arg-type]
                        merge_method=merge_method,  # type: ignore[arg-type]
                        merge_nms_iou=merge_nms_iou,
                        merge_class_agnostic=merge_class_agnostic,
                        merge_top_k=merge_top_k,
                        soft_merge_power=soft_merge_power,
                        soft_merge_semantic=soft_merge_semantic,
                        soft_merge_max_masks=soft_merge_max_masks,
                        progress_desc=f"{method} k{k_shot}/seed{seed}",
                        **dino_cfg,
                    )

            if resume and metrics_path.is_file():
                with metrics_path.open("r", encoding="utf-8") as f:
                    metrics = json.load(f)
                print(f"[fsod_eval] Resume: using existing {metrics_path}")
            else:
                t_eval0 = time.perf_counter()
                metrics = evaluate_predictions(
                    test_gt,
                    predictions,
                    iou_types=iou_types,
                    fixed_threshold_eval=fixed_threshold_eval,
                    fixed_threshold_conf=fixed_threshold_conf,
                    iou_threshold_for_counts=iou_threshold_for_counts,
                )
                eval_seconds = time.perf_counter() - t_eval0
                timing: Dict[str, Any] = {
                    **infer_timing,
                    "eval_seconds": float(eval_seconds),
                }
                if t_ep0 is not None:
                    timing["episode_seconds"] = float(time.perf_counter() - t_ep0)
                elif infer_timing:
                    timing["episode_seconds"] = float(
                        infer_timing.get("inference_seconds", 0.0) + eval_seconds
                    )
                else:
                    timing["episode_seconds"] = float(eval_seconds)
                metrics["timing"] = timing
                write_metrics_json(metrics, metrics_path)
                write_timing_json(timing, ep_dir / "timing.json")

            print(
                format_episode_summary_line(
                    method=method, k_shot=k_shot, seed=seed, metrics=metrics
                )
            )
            log_episode(wandb_run, k_shot=k_shot, seed=seed, metrics=metrics)
            metric_paths.append(metrics_path)

        aggregate = aggregate_episode_metrics(
            metric_paths,
            iou_types=iou_types,
            stat_keys=stat_keys,
            include_fixed_threshold=fixed_threshold_eval,
        )
        agg_path = method_dir / f"aggregate_k{k_shot}.json"
        write_aggregate_json(aggregate, agg_path)
        append_summary_csv_row(
            summary_csv,
            method=method,
            k_shot=k_shot,
            aggregate=aggregate,
            iou_types=iou_types,
            stat_keys=stat_keys,
            include_fixed_threshold=fixed_threshold_eval,
        )
        log_aggregate(wandb_run, k_shot=k_shot, aggregate=aggregate)
        print(f"[fsod_eval] Wrote {agg_path}")
        benchmark_rows.append(
            {
                "method": method,
                "k_shot": k_shot,
                "aggregate": aggregate,
            }
        )

    finish_wandb(wandb_run)
    return benchmark_rows


def _run_multiclass_split_episodes(
    *,
    method_cfg_path: Path,
    method_cfg: Dict[str, Any],
    out_root_path: Path,
    test_gt: Dict[str, Any],
    images_dir_path: Path,
    k_shot: int,
    support_seeds: Sequence[int],
    build_class_supports,
    iou_types: Sequence[str],
    stat_keys: Sequence[str],
    resume: bool,
    fixed_threshold_eval: bool,
    fixed_threshold_conf: float,
    iou_threshold_for_counts: float,
    merge_method: str = "nms",
    merge_nms_iou: float = 0.5,
    merge_class_agnostic: bool = False,
    merge_top_k: int = 100,
    soft_merge_power: float = 0.5,
    soft_merge_semantic: bool = False,
    soft_merge_max_masks: int = 1000,
    wandb_cfg: Dict[str, Any],
    summary_csv: Path,
    support_geometry: str = "auto",
    dino_cfg: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Run fixed k-shot multiclass detect + merge for each support seed.

    ``build_class_supports(support_seed)`` must return
    ``category_id -> single-class support COCO``.
    """
    method = _method_name(method_cfg_path)
    method_dir = out_root_path / method
    method_dir.mkdir(parents=True, exist_ok=True)
    if dino_cfg is None:
        dino_cfg = _parse_dino_cfg(method_cfg)

    wandb_run = maybe_init_wandb(
        {**wandb_cfg, "config": {"method": method, "method_config": str(method_cfg_path)}},
        run_name=f"{out_root_path.name}/{method}",
    )
    benchmark_rows: List[Dict[str, Any]] = []
    if soft_merge_semantic and merge_method != "soft_merge":
        print(
            "[fsod_eval] Ignoring soft_merge_semantic=True because "
            f"merge_method={merge_method!r} (only applies to soft_merge)"
        )
        soft_merge_semantic = False
    if merge_class_agnostic and merge_method != "nms":
        print(
            "[fsod_eval] Ignoring merge_class_agnostic=True because "
            f"merge_method={merge_method!r} (only applies to nms)"
        )
        merge_class_agnostic = False
    merge_cfg = {
        "merge_method": merge_method,
        "merge_nms_iou": merge_nms_iou,
        "merge_class_agnostic": merge_class_agnostic,
        "merge_top_k": merge_top_k,
        "soft_merge_power": soft_merge_power,
        "soft_merge_semantic": soft_merge_semantic,
        "soft_merge_max_masks": soft_merge_max_masks,
    }
    print(f"[fsod_eval] Multiclass split episodes: {_format_merge_log(merge_cfg)}; {_format_dino_log(dino_cfg)}")

    metric_paths: List[Path] = []
    for support_seed in support_seeds:
        ep_dir = method_dir / f"k{k_shot}" / f"seed{support_seed}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        preds_path = ep_dir / "predictions_coco.json"
        metrics_path = ep_dir / "metrics.json"
        support_dir = ep_dir / "support"
        support_dir.mkdir(parents=True, exist_ok=True)

        class_support_cocos = build_class_supports(int(support_seed))
        for cat_id, support in class_support_cocos.items():
            write_coco_json(support, support_dir / f"support_cat{cat_id}.json")

        with (ep_dir / "config_resolved.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(
                {
                    "method_config": str(method_cfg_path),
                    "k_shot": k_shot,
                    "support_seed": support_seed,
                    **merge_cfg,
                    "dino": dict(dino_cfg),
                    "sam3": method_cfg.get("sam3", {}),
                },
                f,
            )

        if resume and preds_path.is_file():
            print(f"[fsod_eval] Resume: using existing {preds_path}")
            predictions = load_coco_json(preds_path)
            infer_timing: Dict[str, float] = {}
            t_ep0 = None
        else:
            t_ep0 = time.perf_counter()
            predictions, infer_timing = run_multiclass_episode_inference(
                class_support_cocos=class_support_cocos,
                test_gt=test_gt,
                method_config=method_cfg,
                images_dir=images_dir_path,
                output_predictions_path=preds_path,
                support_geometry=support_geometry,  # type: ignore[arg-type]
                merge_method=merge_method,  # type: ignore[arg-type]
                merge_nms_iou=merge_nms_iou,
                merge_class_agnostic=merge_class_agnostic,
                merge_top_k=merge_top_k,
                soft_merge_power=soft_merge_power,
                soft_merge_semantic=soft_merge_semantic,
                soft_merge_max_masks=soft_merge_max_masks,
                progress_desc=f"{method} k{k_shot}/seed{support_seed}",
                **dino_cfg,
            )

        if resume and metrics_path.is_file():
            with metrics_path.open("r", encoding="utf-8") as f:
                metrics = json.load(f)
            print(f"[fsod_eval] Resume: using existing {metrics_path}")
        else:
            t_eval0 = time.perf_counter()
            metrics = evaluate_predictions(
                test_gt,
                predictions,
                iou_types=iou_types,
                fixed_threshold_eval=fixed_threshold_eval,
                fixed_threshold_conf=fixed_threshold_conf,
                iou_threshold_for_counts=iou_threshold_for_counts,
            )
            eval_seconds = time.perf_counter() - t_eval0
            timing: Dict[str, Any] = {
                **infer_timing,
                "eval_seconds": float(eval_seconds),
            }
            if t_ep0 is not None:
                timing["episode_seconds"] = float(time.perf_counter() - t_ep0)
            elif infer_timing:
                timing["episode_seconds"] = float(
                    infer_timing.get("inference_seconds", 0.0) + eval_seconds
                )
            else:
                timing["episode_seconds"] = float(eval_seconds)
            metrics["timing"] = timing
            write_metrics_json(metrics, metrics_path)
            write_timing_json(timing, ep_dir / "timing.json")

        print(
            format_episode_summary_line(
                method=method,
                k_shot=k_shot,
                seed=support_seed,
                metrics=metrics,
            )
        )
        log_episode(wandb_run, k_shot=k_shot, seed=support_seed, metrics=metrics)
        metric_paths.append(metrics_path)

    aggregate = aggregate_episode_metrics(
        metric_paths,
        iou_types=iou_types,
        stat_keys=stat_keys,
        include_fixed_threshold=fixed_threshold_eval,
    )
    agg_path = method_dir / f"aggregate_k{k_shot}.json"
    write_aggregate_json(aggregate, agg_path)
    append_summary_csv_row(
        summary_csv,
        method=method,
        k_shot=k_shot,
        aggregate=aggregate,
        iou_types=iou_types,
        stat_keys=stat_keys,
        include_fixed_threshold=fixed_threshold_eval,
    )
    log_aggregate(wandb_run, k_shot=k_shot, aggregate=aggregate)
    print(f"[fsod_eval] Wrote {agg_path}")
    benchmark_rows.append({"method": method, "k_shot": k_shot, "aggregate": aggregate})

    finish_wandb(wandb_run)
    return benchmark_rows


def _run_fsdet_split_episodes(
    *,
    method_cfg_path: Path,
    method_cfg: Dict[str, Any],
    out_root_path: Path,
    test_gt: Dict[str, Any],
    images_dir_path: Path,
    vocsplit_root: Path,
    split: int,
    k_shot: int,
    support_seeds: Sequence[int],
    iou_types: Sequence[str],
    stat_keys: Sequence[str],
    resume: bool,
    fixed_threshold_eval: bool,
    fixed_threshold_conf: float,
    iou_threshold_for_counts: float,
    merge_method: str = "nms",
    merge_nms_iou: float = 0.5,
    merge_class_agnostic: bool = False,
    merge_top_k: int = 100,
    soft_merge_power: float = 0.5,
    soft_merge_semantic: bool = False,
    soft_merge_max_masks: int = 1000,
    wandb_cfg: Dict[str, Any],
    summary_csv: Path,
    support_geometry: str = "auto",
) -> List[Dict[str, Any]]:
    """Run one FsDet split job: fixed k-shot support per class, multiclass detect + merge."""

    def build_class_supports(support_seed: int) -> Dict[int, Dict[str, Any]]:
        class_support_cocos, _, _manifest = build_fsdet_pascal_split(
            test_gt,
            split=split,
            images_root=images_dir_path,
            vocsplit_root=vocsplit_root,
            k_shot=k_shot,
            support_seed=support_seed,
        )
        return class_support_cocos

    return _run_multiclass_split_episodes(
        method_cfg_path=method_cfg_path,
        method_cfg=method_cfg,
        out_root_path=out_root_path,
        test_gt=test_gt,
        images_dir_path=images_dir_path,
        k_shot=k_shot,
        support_seeds=support_seeds,
        build_class_supports=build_class_supports,
        iou_types=iou_types,
        stat_keys=stat_keys,
        resume=resume,
        fixed_threshold_eval=fixed_threshold_eval,
        fixed_threshold_conf=fixed_threshold_conf,
        iou_threshold_for_counts=iou_threshold_for_counts,
        merge_method=merge_method,
        merge_nms_iou=merge_nms_iou,
        merge_class_agnostic=merge_class_agnostic,
        merge_top_k=merge_top_k,
        soft_merge_power=soft_merge_power,
        soft_merge_semantic=soft_merge_semantic,
        soft_merge_max_masks=soft_merge_max_masks,
        wandb_cfg=wandb_cfg,
        summary_csv=summary_csv,
        support_geometry=support_geometry,
    )


def run_episodic(config: Dict[str, Any], *, resume_dir: Path | None = None) -> None:
    dataset = config.get("dataset") or {}
    benchmark = dataset.get("benchmark")
    if benchmark:
        run_benchmark_episodic(config)
        return

    evaluate = config.get("evaluate") or {}
    wandb_cfg = config.get("wandb") or {}
    method_configs: List[str] = coerce_str_list(config.get("method_configs"))
    if not method_configs:
        raise ValueError("method_configs must list at least one SAM3 YAML config path")

    images_dir = dataset.get("images_dir")
    images_dir_path = Path(images_dir).expanduser().resolve() if images_dir else None
    support_image_frac = float(dataset.get("support_image_frac", 0.3))
    split_seed = int(dataset.get("split_seed", 0))

    k_shots = [int(k) for k in evaluate.get("k_shots", [5])]
    seeds = [int(s) for s in evaluate.get("seeds", [0, 1, 2, 3, 4])]
    iou_types = list(evaluate.get("iou_types", ["bbox", "segm"]))
    stat_keys = _resolve_stat_keys(evaluate)
    resume = bool(evaluate.get("resume", True))
    fixed_threshold_eval = bool(evaluate.get("fixed_threshold_eval", False))
    fixed_threshold_conf = float(evaluate.get("fixed_threshold_conf", 0.5))
    iou_threshold_for_counts = float(evaluate.get("iou_threshold_for_counts", 0.5))
    merge_cfg = _parse_merge_evaluate_cfg(evaluate)
    max_test_images = evaluate.get("max_test_images")
    support_geometry = str(
        evaluate.get("support_geometry", dataset.get("support_geometry", "auto"))
    )

    if resume_dir is not None:
        out_root_path = Path(resume_dir).expanduser().resolve()
        if not out_root_path.is_dir():
            raise FileNotFoundError(f"--resume-dir is not a directory: {out_root_path}")
        print(f"[fsod_eval] Resuming in existing run dir {out_root_path}")
    else:
        out_root = unique_run_dir(
            config.get("output_dir", "./outputs/fsod_eval"), config.get("run_id", "fsod")
        )
        out_root_path = Path(out_root)
        out_root_path.mkdir(parents=True, exist_ok=True)
    with (out_root_path / "episodic_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)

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
            before_n = len(support_pool.get("annotations", []))
            support_pool = filter_coco_by_category_ids(support_pool, category_ids)
            test_gt = filter_coco_by_category_ids(test_gt, category_ids)
            print(
                f"[fsod_eval] Filtered to category_ids={category_ids}: "
                f"support {before_n} -> {len(support_pool['annotations'])} anns; "
                f"test {len(test_gt['annotations'])} anns / {len(test_gt['images'])} images"
            )
            write_coco_json(support_pool, out_root_path / "filtered_support_pool.json")
            write_coco_json(test_gt, out_root_path / "filtered_test_gt.json")
        # ArTaxOr etc. use string image/ann ids; coerce before split I/O and sampling.
        support_pool = ensure_integer_coco_ids(support_pool)
        test_gt = ensure_integer_coco_ids(test_gt)
        support_pool, test_gt, _manifest = _ensure_fixed_split(
            support_pool,
            test_gt,
            out_root_path / "split",
            resume=resume,
            source={
                "support_pool": str(support_pool_path),
                "test_gt": str(test_gt_path),
                "support_image_subdir": dataset.get("support_image_subdir"),
                "test_image_subdir": dataset.get("test_image_subdir"),
            },
            # UODD-style bbox-only COCO: keep maskless anns for bbox / polygon_from_bbox*.
            require_segmentation=(
                support_geometry
                not in ("bbox", "polygon_from_bbox", "polygon_from_bbox_and_box")
            ),
        )
        # Resume may reload a pre-normalization split still containing string ids.
        support_pool = ensure_integer_coco_ids(support_pool)
        test_gt = ensure_integer_coco_ids(test_gt)
    elif coco_gt_key:
        coco_gt_path = Path(coco_gt_key).expanduser().resolve()
        coco_gt = load_coco_json(coco_gt_path)
        if category_ids is not None:
            before_n = len(coco_gt.get("annotations", []))
            coco_gt = filter_coco_by_category_ids(coco_gt, category_ids)
            print(
                f"[fsod_eval] Filtered to category_ids={category_ids}: "
                f"{before_n} -> {len(coco_gt['annotations'])} annotations, "
                f"{len(coco_gt['images'])} images"
            )
            write_coco_json(coco_gt, out_root_path / "filtered_gt.json")

        coco_gt = ensure_integer_coco_ids(coco_gt)
        support_pool, test_gt, _manifest = _ensure_split(
            coco_gt,
            out_root_path / "split",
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
            "dataset must set either coco_gt (random image split) or both "
            "support_pool and test_gt (fixed train/test)"
        )

    test_gt = _maybe_cap_test_images(test_gt, max_test_images)

    summary_csv = out_root_path / "summary.csv"
    for method_cfg_path_str in method_configs:
        method_cfg_path = _resolve_method_config_path(method_cfg_path_str)
        method_cfg = load_config_file(str(method_cfg_path))
        _run_method_episodes(
            method_cfg_path=method_cfg_path,
            method_cfg=method_cfg,
            out_root_path=out_root_path,
            support_pool=support_pool,
            test_gt=test_gt,
            images_dir_path=images_dir_path,
            k_shots=k_shots,
            seeds=seeds,
            iou_types=iou_types,
            stat_keys=stat_keys,
            resume=resume,
            fixed_threshold_eval=fixed_threshold_eval,
            fixed_threshold_conf=fixed_threshold_conf,
            iou_threshold_for_counts=iou_threshold_for_counts,
            wandb_cfg=wandb_cfg,
            summary_csv=summary_csv,
            support_geometry=support_geometry,
            **merge_cfg,
            dino_cfg=_parse_dino_cfg(method_cfg, evaluate),
        )

    print(f"[fsod_eval] Done. Outputs under {out_root_path}")


def _append_benchmark_summary_row(
    csv_path: Path,
    *,
    benchmark: str,
    job: Dict[str, Any],
    method: str,
    aggregate: Dict[str, Any],
    iou_type: str = "bbox",
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "benchmark",
        "split",
        "class_name",
        "method",
        "k_shot",
        "n_episodes",
        "bbox_AP_mean",
        "bbox_AP50_mean",
        "bbox_AP75_mean",
    ]
    block = (aggregate.get("by_iou_type") or {}).get(iou_type) or {}
    row = {
        "benchmark": benchmark,
        "split": job.get("split", ""),
        "class_name": job.get("class_name", ""),
        "method": method,
        "k_shot": job.get("k_shot", ""),
        "n_episodes": aggregate.get("n_episodes", 0),
        "bbox_AP_mean": (block.get("AP") or {}).get("mean", float("nan")),
        "bbox_AP50_mean": (block.get("AP50") or {}).get("mean", float("nan")),
        "bbox_AP75_mean": (block.get("AP75") or {}).get("mean", float("nan")),
    }
    write_header = not csv_path.is_file()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_benchmark_episodic(config: Dict[str, Any]) -> None:
    dataset = config.get("dataset") or {}
    evaluate = config.get("evaluate") or {}
    wandb_cfg = config.get("wandb") or {}
    method_configs: List[str] = coerce_str_list(config.get("method_configs"))
    if not method_configs:
        raise ValueError("method_configs must list at least one SAM3 YAML config path")

    benchmark = str(dataset["benchmark"])
    if benchmark not in ("fsdet_pascal", "fsod_vfm_pascal"):
        raise ValueError(
            f"Unknown benchmark {benchmark!r}. "
            "fsod_eval supports dataset.benchmark: fsdet_pascal | fsod_vfm_pascal "
            "(use fss_eval for FSS-SAM3 PASCAL-5i / COCO-20i)."
        )

    coco_gt_path = Path(dataset["coco_gt"]).expanduser().resolve()
    images_dir_path = Path(dataset["images_dir"]).expanduser().resolve()
    k_shots = [int(k) for k in evaluate.get("k_shots", [1, 5])]
    iou_types = list(evaluate.get("iou_types", ["bbox"]))
    stat_keys = _resolve_stat_keys(evaluate)
    resume = bool(evaluate.get("resume", True))
    fixed_threshold_eval = bool(evaluate.get("fixed_threshold_eval", False))
    fixed_threshold_conf = float(evaluate.get("fixed_threshold_conf", 0.5))
    iou_threshold_for_counts = float(evaluate.get("iou_threshold_for_counts", 0.5))
    # FSOD-VFM ships seed33 JSONs; FsDet uses seed 0 = root vocsplit files.
    default_seeds = [33] if benchmark == "fsod_vfm_pascal" else [0]
    support_seeds = [int(s) for s in evaluate.get("seeds", default_seeds)]
    default_geometry = "bbox" if benchmark == "fsod_vfm_pascal" else "auto"
    support_geometry = str(
        evaluate.get("support_geometry", dataset.get("support_geometry", default_geometry))
    )
    merge_cfg = _parse_merge_evaluate_cfg(evaluate)
    max_test_images = evaluate.get("max_test_images")

    out_parent = Path(config.get("output_dir", "./outputs/fsod_eval")).expanduser()
    run_id = config.get("run_id", "benchmark")
    out_parent.mkdir(parents=True, exist_ok=True)
    benchmark_summary_csv = out_parent / f"{run_id}_benchmark_summary.csv"
    if benchmark_summary_csv.is_file() and not resume:
        benchmark_summary_csv.unlink()

    coco_gt = load_coco_json(coco_gt_path)

    splits = dataset.get("splits", [1, 2, 3])
    if isinstance(splits, int):
        splits = [splits]
    splits = [int(s) for s in splits]

    if benchmark == "fsdet_pascal":
        vocsplit_root = Path(
            dataset.get(
                "vocsplit_root",
                "/home/heather/phd_data/benchmarks/fsdet_vocsplit",
            )
        ).expanduser().resolve()
        jobs = [
            {**job, "vocsplit_root": str(vocsplit_root)}
            for job in iter_fsdet_pascal_benchmark_jobs(splits=splits, k_shots=k_shots)
        ]
    else:
        # FSOD-VFM: https://github.com/Intellindust-AI-Lab/FSOD-VFM
        # Support JSONs under data/Pascal/vocsplit/ (often mirrored as PascalVOC/vocsplit).
        benchmark_root = Path(
            dataset.get(
                "benchmark_root",
                "/home/heather/phd_data/benchmarks/fss_sam3/data/PascalVOC",
            )
        ).expanduser().resolve()
        jobs = [
            {**job, "benchmark_root": str(benchmark_root)}
            for job in iter_fsod_vfm_pascal_benchmark_jobs(splits=splits, k_shots=k_shots)
        ]

    for job in jobs:
        k_shot = int(job["k_shot"])
        split = int(job["split"])
        job_run_id = f"{run_id}_split{split}_k{k_shot}"

        if benchmark == "fsdet_pascal":
            vocsplit_root = Path(job["vocsplit_root"])
            _, test_gt, manifest = build_fsdet_pascal_split(
                coco_gt,
                split=split,
                images_root=images_dir_path,
                vocsplit_root=vocsplit_root,
                k_shot=k_shot,
                support_seed=support_seeds[0],
            )

            def build_class_supports(support_seed: int, _split=split, _k=k_shot, _root=vocsplit_root):
                class_support, _, _ = build_fsdet_pascal_split(
                    test_gt,
                    split=_split,
                    images_root=images_dir_path,
                    vocsplit_root=_root,
                    k_shot=_k,
                    support_seed=support_seed,
                )
                return class_support

        else:
            benchmark_root = Path(job["benchmark_root"])
            _, test_gt, manifest = build_fsod_vfm_pascal_split(
                coco_gt,
                split=split,
                images_root=images_dir_path,
                benchmark_root=benchmark_root,
                k_shot=k_shot,
                support_seed=support_seeds[0],
            )

            def build_class_supports(support_seed: int, _split=split, _k=k_shot, _root=benchmark_root):
                class_support, _, _ = build_fsod_vfm_pascal_split(
                    coco_gt,
                    split=_split,
                    images_root=images_dir_path,
                    benchmark_root=_root,
                    k_shot=_k,
                    support_seed=support_seed,
                )
                return class_support

        manifest["split"] = split

        out_root_path = Path(unique_run_dir(str(out_parent), job_run_id))
        out_root_path.mkdir(parents=True, exist_ok=True)
        job_config = dict(config)
        job_config["dataset"] = {
            **dataset,
            "category_ids": manifest.get("novel_category_ids"),
        }
        job_config["run_id"] = job_run_id
        with (out_root_path / "episodic_config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(job_config, f)

        split_dir = out_root_path / "split"
        if resume and (split_dir / "test_gt.json").is_file():
            test_gt = load_coco_json(split_dir / "test_gt.json")
            print(f"[fsod_eval] Reusing benchmark split under {split_dir}")
        else:
            split_dir.mkdir(parents=True, exist_ok=True)
            write_coco_json(test_gt, split_dir / "test_gt.json")
            with (split_dir / "split_manifest.json").open("w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
        print(
            f"[fsod_eval] Benchmark job {job_run_id}: "
            f"{manifest['n_test_annotations']} novel test anns "
            f"({len(manifest.get('novel_classes', []))} classes)"
        )

        # Cap after writing/loading the full split so smoke runs stay resume-compatible.
        test_gt = _maybe_cap_test_images(test_gt, max_test_images)

        summary_csv = out_root_path / "summary.csv"
        for method_cfg_path_str in method_configs:
            method_cfg_path = _resolve_method_config_path(method_cfg_path_str)
            method_cfg = load_config_file(str(method_cfg_path))
            rows = _run_multiclass_split_episodes(
                method_cfg_path=method_cfg_path,
                method_cfg=method_cfg,
                out_root_path=out_root_path,
                test_gt=test_gt,
                images_dir_path=images_dir_path,
                k_shot=k_shot,
                support_seeds=support_seeds,
                build_class_supports=build_class_supports,
                iou_types=iou_types,
                stat_keys=stat_keys,
                resume=resume,
                fixed_threshold_eval=fixed_threshold_eval,
                fixed_threshold_conf=fixed_threshold_conf,
                iou_threshold_for_counts=iou_threshold_for_counts,
                **merge_cfg,
                wandb_cfg=wandb_cfg,
                summary_csv=summary_csv,
                support_geometry=support_geometry,
                dino_cfg=_parse_dino_cfg(method_cfg, evaluate),
            )
            summary_job = {**job, "k_shot": k_shot, "class_name": "novel_all"}
            for row in rows:
                _append_benchmark_summary_row(
                    benchmark_summary_csv,
                    benchmark=benchmark,
                    job=summary_job,
                    method=row["method"],
                    aggregate=row["aggregate"],
                )

    print(f"[fsod_eval] Benchmark done. Summary: {benchmark_summary_csv}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Episodic few-shot evaluation for SAM3 exemplar configs (COCO GT).",
    )
    parser.add_argument("-c", "--config", required=True, help="Episodic YAML config path.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override config with key=value (supports dotted keys; "
        "bare path or [path,] / '[\"path\"]' for method_configs).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print merged config then exit.")
    parser.add_argument(
        "--resume-dir",
        type=Path,
        default=None,
        help=(
            "Reuse this existing run directory instead of creating a new timestamped "
            "folder. Completed episode predictions/metrics are skipped when "
            "evaluate.resume is true (the default)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    config = load_config_file(args.config)
    for raw in args.set:
        key, val = parse_kv_override(raw)
        set_by_dotted_key(config, key, val)

    if args.dry_run:
        print("Merged config:")
        pprint(config)
        return 0

    run_episodic(config, resume_dir=args.resume_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
