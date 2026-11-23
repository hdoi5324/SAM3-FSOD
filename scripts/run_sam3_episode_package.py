#!/usr/bin/env python3
"""Run ExemplarSegmentation SAM3 exemplar detection on one episode package.

Writes NTTT-compatible metrics under ``<package>/sam3_work/`` so results can be
compared with NTTT / FSOD-VFM / FSS-SAM3 on the same support + test JSON.

Example::

    uv run --extra cu124 python scripts/run_sam3_episode_package.py \\
      --package-dir outputs/episode_packages/13393/k1_seed42 \\
      --images-dir outputs/coco_13393/images \\
      --method-config configs/fsod_eval/method_sam3_mean_ex_embed_per_image.yaml \\
      --devices 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_SUBDIR = "sam3_work"

COCO_STAT_NAMES = [
    "AP IoU=0.50:0.95",
    "AP IoU=0.50",
    "AP IoU=0.75",
    "AP small",
    "AP medium",
    "AP large",
    "AR maxDets=1",
    "AR maxDets=10",
    "AR maxDets=100",
    "AR small",
    "AR medium",
    "AR large",
]

STAT_KEY_TO_COCO_IDX = {
    "AP": 0,
    "AP50": 1,
    "AP75": 2,
    "APs": 3,
    "APm": 4,
    "APl": 5,
    "AR1": 6,
    "AR10": 7,
    "AR100": 8,
    "ARs": 9,
    "ARm": 10,
    "ARl": 11,
}


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def resolve_images_dir(
    package_dir: Path,
    provenance: Dict[str, Any],
    *,
    override: Optional[Path] = None,
) -> Path:
    if override is not None:
        images_dir = override.expanduser().resolve()
        if not images_dir.is_dir():
            raise SystemExit(f"--images-dir does not exist: {images_dir}")
    else:
        files = provenance.get("files") or {}
        symlink_name = files.get("images_symlink", "images")
        images_dir = package_dir / symlink_name
        if images_dir.exists():
            images_dir = images_dir.resolve()
        else:
            fallback = provenance.get("images_dir")
            if not fallback or not Path(fallback).exists():
                raise SystemExit(
                    f"Could not resolve images dir for {package_dir}; pass --images-dir"
                )
            images_dir = Path(fallback).resolve()

    # Dataset exports often store files under images/default/<basename>.
    support_name = (provenance.get("files") or {}).get("support", "support.json")
    support_path = package_dir / support_name
    if support_path.is_file():
        support = _load_json(support_path)
        images = support.get("images") or []
        if images:
            fn = images[0]["file_name"]
            if not (images_dir / fn).is_file():
                nested = images_dir / "default" / Path(fn).name
                if nested.is_file():
                    return images_dir / "default"
    return images_dir


def write_coco_eval_stats_txt(stats_path: Path, bbox_stats: Sequence[float]) -> None:
    lines = ["===== BBOX RESULTS ====="]
    for name, val in zip(COCO_STAT_NAMES, bbox_stats):
        lines.append(f"{name}: {float(val):.4f}")
    lines.append("")
    stats_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def stats_dict_to_coco_list(stats: Dict[str, float]) -> List[float]:
    out = [0.0] * len(COCO_STAT_NAMES)
    for key, idx in STAT_KEY_TO_COCO_IDX.items():
        if key in stats:
            out[idx] = float(stats[key])
    return out


def load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML required (uv run / project deps)") from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise SystemExit(f"Method config must be a mapping: {path}")
    return data


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--package-dir", type=Path, required=True)
    p.add_argument("--images-dir", type=Path, default=None)
    p.add_argument(
        "--method-config",
        type=Path,
        default=REPO_ROOT / "configs/fsod_eval/method_sam3_mean_ex_embed_per_image.yaml",
    )
    p.add_argument("--devices", type=str, default="0")
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--work-subdir",
        type=str,
        default=WORK_SUBDIR,
        help=f"Package subdirectory for metrics/preds (default: {WORK_SUBDIR})",
    )
    p.add_argument(
        "--support-geometry",
        type=str,
        default="auto",
        choices=["auto", "polygon", "bbox", "polygon_from_bbox", "polygon_from_bbox_and_box"],
    )
    p.add_argument(
        "--merge-class-agnostic",
        action="store_true",
        help="Apply box NMS across all instances (not per class). Default is class-aware.",
    )
    p.add_argument(
        "--dino-score-alpha",
        type=float,
        default=None,
        help="Additive fusion weight: score = alpha*sam3 + (1-alpha)*dino_cosine_pred. "
        "Default: method config dino.score_alpha, else 0.5 (journal). "
        "Use 1.0 for SAM3-only ranking (dino fields are still written).",
    )
    p.add_argument(
        "--no-dino-score",
        action="store_true",
        help="Disable DINOv2 prototype scoring (baseline SAM3 only, no dino_* fields).",
    )
    p.add_argument("--dinov2-name", type=str, default=None, help="Default: method config dino.model, else dinov2_vitl14")
    p.add_argument("--dino-long-side", type=int, default=None, help="Default: method config dino.long_side, else 630")
    p.add_argument(
        "--dino-device",
        type=str,
        default="auto",
        help="DINO device: auto (same as SAM3, default), cpu (low VRAM), or cuda.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    package_dir = args.package_dir.expanduser().resolve()
    if not package_dir.is_dir():
        raise SystemExit(f"Package dir does not exist: {package_dir}")

    prov_path = package_dir / "provenance.json"
    if not prov_path.is_file():
        raise SystemExit(f"Missing provenance.json in {package_dir}")
    provenance = _load_json(prov_path)

    work_subdir = str(args.work_subdir).strip() or WORK_SUBDIR
    if "/" in work_subdir or "\\" in work_subdir or work_subdir in (".", ".."):
        raise SystemExit(f"--work-subdir must be a single directory name, got: {work_subdir!r}")
    work_dir = package_dir / work_subdir
    stats_file = work_dir / "coco_eval_stats_.txt"
    if stats_file.is_file() and not args.force:
        print(f"SKIP (already done): {package_dir.name} -> {stats_file}")
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = args.devices
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))

    images_dir = resolve_images_dir(package_dir, provenance, override=args.images_dir)
    files = provenance.get("files") or {}
    support_path = package_dir / files.get("support", "support.json")
    test_gt_path = package_dir / files.get("test_gt", "test_gt.json")
    if not support_path.is_file():
        raise SystemExit(f"Missing support JSON: {support_path}")
    if not test_gt_path.is_file():
        raise SystemExit(f"Missing test GT: {test_gt_path}")

    method_cfg_path = args.method_config.expanduser()
    if not method_cfg_path.is_file():
        cand = REPO_ROOT / method_cfg_path
        if cand.is_file():
            method_cfg_path = cand
        else:
            raise SystemExit(f"Method config not found: {args.method_config}")
    method_cfg = load_yaml(method_cfg_path)

    support_coco = _load_json(support_path)
    test_gt = _load_json(test_gt_path)
    work_dir.mkdir(parents=True, exist_ok=True)
    pred_path = work_dir / "predictions_coco.json"
    metrics_path = work_dir / "metrics.json"

    from fsod_eval.infer_episode import run_episode_inference, run_multiclass_episode_inference
    from fsod_eval.metrics import evaluate_predictions, write_metrics_json, write_timing_json
    from fsod_eval.sample_support import split_support_coco_by_category

    cats = {int(a["category_id"]) for a in support_coco.get("annotations", [])}
    # DINO settings: CLI flag > method config `dino:` block > journal defaults.
    _dino_block = method_cfg.get("dino") if isinstance(method_cfg.get("dino"), dict) else {}
    _alpha = args.dino_score_alpha
    if _alpha is None:
        _alpha = _dino_block.get("score_alpha", _dino_block.get("alpha", 0.5))
    _dino_enabled = bool(_dino_block.get("enabled", True)) and not bool(args.no_dino_score)
    dino_kwargs = dict(
        dino_enable=_dino_enabled,
        dino_score_alpha=float(_alpha),
        dinov2_name=str(args.dinov2_name or _dino_block.get("model") or _dino_block.get("dinov2_name") or "dinov2_vitl14"),
        dino_long_side=int(args.dino_long_side or _dino_block.get("long_side") or _dino_block.get("dino_long_side") or 630),
        dino_device=str(args.dino_device),
    )
    # Keep downstream run_invocation logging consistent with resolved values.
    args.dino_score_alpha = float(_alpha)
    args.dinov2_name = dino_kwargs["dinov2_name"]
    t0 = time.perf_counter()
    if len(cats) <= 1:
        predictions, timing = run_episode_inference(
            support_coco=support_coco,
            test_gt=test_gt,
            method_config=method_cfg,
            images_dir=images_dir,
            output_predictions_path=pred_path,
            support_geometry=args.support_geometry,
            merge_class_agnostic=args.merge_class_agnostic,
            **dino_kwargs,
        )
    else:
        class_supports = split_support_coco_by_category(support_coco)
        predictions, timing = run_multiclass_episode_inference(
            class_support_cocos=class_supports,
            test_gt=test_gt,
            method_config=method_cfg,
            images_dir=images_dir,
            output_predictions_path=pred_path,
            support_geometry=args.support_geometry,
            merge_class_agnostic=args.merge_class_agnostic,
            **dino_kwargs,
        )
    infer_s = time.perf_counter() - t0

    metrics = evaluate_predictions(test_gt, predictions, iou_types=("bbox",))
    metrics["timing"] = {
        **timing,
        "inference_seconds": round(infer_s, 3),
        "episode_seconds": round(infer_s, 3),
    }
    write_metrics_json(metrics, metrics_path)
    write_timing_json(
        {
            "fill_memory_s": timing.get("encode_seconds"),
            "postprocess_memory_s": None,
            "test_s": timing.get("detect_seconds"),
            "total_s": round(infer_s, 3),
            "test_s_per_image": (
                round(float(timing.get("detect_seconds", 0.0)) / max(1, provenance.get("n_test_images") or 1), 4)
            ),
            "n_test_images": provenance.get("n_test_images"),
        },
        work_dir / "timing.json",
    )

    bbox_stats = stats_dict_to_coco_list((metrics.get("bbox") or {}).get("stats") or {})
    write_coco_eval_stats_txt(stats_file, bbox_stats)

    _dump_json(
        work_dir / "run_invocation.json",
        {
            "package_dir": str(package_dir),
            "k_shot": provenance.get("k_shot"),
            "seed": provenance.get("seed"),
            "method_config": str(method_cfg_path),
            "images_dir": str(images_dir),
            "support": str(support_path),
            "test_gt": str(test_gt_path),
            "hashes": provenance.get("hashes"),
            "cuda_visible_devices": args.devices,
            "dino_score_alpha": float(args.dino_score_alpha),
            "dino_enable": bool(dino_kwargs["dino_enable"]),
            "dinov2_name": str(args.dinov2_name),
        },
    )
    bbox = (metrics.get("bbox") or {}).get("stats") or {}
    print(
        f"Done SAM3: AP={bbox.get('AP', float('nan')):.4f} "
        f"AP50={bbox.get('AP50', float('nan')):.4f} "
        f"AR100={bbox.get('AR100', float('nan')):.4f} -> {stats_file}"
    )


if __name__ == "__main__":
    main()
