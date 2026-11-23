#!/usr/bin/env python3
"""Ablate additive DINO score fusion without re-running SAM3 inference.

Reads a ``predictions_coco.json`` that already contains ``sam3_score`` and
``dino_cosine`` (written by episodic inference with DINO enabled), rewrites
``score`` for each alpha, optionally relabels to ``dino_best_category_id``,
and evaluates against test GT.

Usage::

    uv run --extra cu124 python scripts/ablate_dino_score_alpha.py \\
      --predictions outputs/.../sam3_work/predictions_coco.json \\
      --gt outputs/.../test_gt.json \\
      --alphas 0,0.25,0.5,0.75,1.0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from fsod_eval.dino_prototypes import fuse_sam3_dino_score  # noqa: E402
from fsod_eval.metrics import evaluate_predictions  # noqa: E402


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_alphas(s: str) -> list[float]:
    vals = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(float(part))
    if not vals:
        raise argparse.ArgumentTypeError("Need at least one alpha")
    return vals


def ablate_alphas_on_predictions(
    preds: dict[str, Any],
    gt: dict[str, Any],
    alphas: Sequence[float],
    *,
    relabel_dino: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate each alpha; return rows with AP/AP50/AR100/AR50_100 (bbox)."""
    anns = list(preds.get("annotations", []))
    if not anns:
        raise ValueError("No annotations in predictions")
    sample = anns[0]
    if "dino_cosine" not in sample and "dino_cosine_pred" not in sample:
        raise ValueError(
            "Predictions lack dino_cosine fields; re-run inference with DINO enabled"
        )

    rows_out: list[dict[str, Any]] = []
    for alpha in alphas:
        rescored = rescore_annotations(
            anns, alpha=float(alpha), relabel_dino=bool(relabel_dino)
        )
        metrics = evaluate_predictions(gt, {**preds, "annotations": rescored}, iou_types=("bbox",))
        bbox_block = metrics.get("bbox") or {}
        bbox = bbox_block.get("stats") or {}
        rows_out.append(
            {
                "alpha": float(alpha),
                "relabel_dino": bool(relabel_dino),
                "AP": bbox.get("AP"),
                "AP50": bbox.get("AP50"),
                "AP75": bbox.get("AP75"),
                "AR100": bbox.get("AR100"),
                "AR50_100": bbox_block.get("AR50_100"),
                "n_pred": len(rescored),
            }
        )
    return rows_out


def rescore_annotations(
    anns: list[dict],
    *,
    alpha: float,
    relabel_dino: bool,
) -> list[dict]:
    out: list[dict] = []
    missing = 0
    for ann in anns:
        row = dict(ann)
        sam3 = row.get("sam3_score", row.get("score"))
        cos_map = row.get("dino_cosine") or {}
        if relabel_dino and row.get("dino_best_category_id") is not None:
            row["category_id"] = int(row["dino_best_category_id"])
        cat_key = str(int(row["category_id"]))
        if "dino_cosine_pred" in row and not relabel_dino:
            dino_pred = float(row["dino_cosine_pred"])
        else:
            dino_pred = float(cos_map.get(cat_key, 0.0))
        if sam3 is None:
            missing += 1
            sam3 = float(row.get("score", 0.0))
        row["sam3_score"] = float(sam3)
        row["dino_cosine_pred"] = dino_pred
        row["score"] = fuse_sam3_dino_score(
            float(sam3), dino_pred, alpha=float(alpha)
        )
        out.append(row)
    if missing:
        print(f"  warning: {missing} anns missing sam3_score; used score fallback")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument(
        "--alphas",
        type=_parse_alphas,
        default=_parse_alphas("0,0.25,0.5,0.75,1.0"),
    )
    ap.add_argument(
        "--relabel-dino",
        action="store_true",
        help="Set category_id to dino_best_category_id before fusion",
    )
    ap.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Default: <predictions_dir>/dino_alpha_ablation.csv",
    )
    ap.add_argument(
        "--write-preds-dir",
        type=Path,
        default=None,
        help="If set, write rescored predictions_coco_alpha{a}.json here",
    )
    args = ap.parse_args()

    preds_path = args.predictions.resolve()
    gt_path = args.gt.resolve()
    preds = _load_json(preds_path)
    gt = _load_json(gt_path)
    anns = list(preds.get("annotations", []))
    if not anns:
        raise SystemExit("No annotations in predictions")
    sample = anns[0]
    if "dino_cosine" not in sample and "dino_cosine_pred" not in sample:
        raise SystemExit(
            "Predictions lack dino_cosine fields; re-run inference with DINO enabled"
        )

    out_csv = (
        args.output_csv.resolve()
        if args.output_csv
        else preds_path.parent / "dino_alpha_ablation.csv"
    )
    print(f"Ablating {len(args.alphas)} alphas on {len(anns)} anns")
    rows_out = ablate_alphas_on_predictions(
        preds,
        gt,
        args.alphas,
        relabel_dino=bool(args.relabel_dino),
    )
    for row in rows_out:
        alpha = float(row["alpha"])
        if args.write_preds_dir is not None:
            rescored = rescore_annotations(
                anns, alpha=alpha, relabel_dino=bool(args.relabel_dino)
            )
            pred_obj = {
                **preds,
                "annotations": rescored,
                "info": {
                    **(preds.get("info") or {}),
                    "dino_score_fusion_ablation": {
                        "alpha": alpha,
                        "relabel_dino": bool(args.relabel_dino),
                        "source_predictions": str(preds_path),
                    },
                },
            }
            args.write_preds_dir.mkdir(parents=True, exist_ok=True)
            tag = f"{alpha:.2f}".replace(".", "p")
            out_p = args.write_preds_dir / f"predictions_coco_alpha{tag}.json"
            with out_p.open("w", encoding="utf-8") as f:
                json.dump(pred_obj, f)
            print(f"  wrote {out_p}")
        print(
            f"  alpha={alpha:.2f} AP={row['AP']:.4f} AP50={row['AP50']:.4f} "
            f"AR100={row['AR100']:.4f} AR50@100={float(row['AR50_100']):.4f}"
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
