"""Aggregate episode metrics across seeds (FsDet aggregate_seeds style)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from fsod_eval.metrics import FIXED_THRESHOLD_STAT_KEYS

DEFAULT_AGGREGATE_STAT_KEYS = (
    "AP",
    "AP50",
    "AP75",
    "AR1",
    "AR10",
    "AR100",
    "ARs",
    "ARm",
    "ARl",
)


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan"), float("nan")
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(var)


def aggregate_episode_metrics(
    episode_metric_paths: Iterable[Path],
    *,
    iou_types: Sequence[str],
    stat_keys: Sequence[str] = DEFAULT_AGGREGATE_STAT_KEYS,
    include_fixed_threshold: bool = False,
) -> Dict[str, Any]:
    """
    Load per-episode ``metrics.json`` files and compute mean±std per iou_type/stat.
    """
    by_type: Dict[str, Dict[str, List[float]]] = {
        t: {k: [] for k in stat_keys} for t in iou_types
    }
    ft_by_type: Dict[str, Dict[str, List[float]]] = {
        t: {k: [] for k in FIXED_THRESHOLD_STAT_KEYS} for t in iou_types
    }
    n = 0
    for path in episode_metric_paths:
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        n += 1
        for iou_type in iou_types:
            block = payload.get(iou_type) or {}
            stats = block.get("stats") or {}
            for key in stat_keys:
                if key in stats:
                    by_type[iou_type][key].append(float(stats[key]))
            if include_fixed_threshold:
                ft = block.get("fixed_threshold") or {}
                for key in FIXED_THRESHOLD_STAT_KEYS:
                    if key in ft:
                        ft_by_type[iou_type][key].append(float(ft[key]))

    out: Dict[str, Any] = {"n_episodes": n, "by_iou_type": {}}
    for iou_type in iou_types:
        out["by_iou_type"][iou_type] = {}
        for key in stat_keys:
            mean, std = _mean_std(by_type[iou_type][key])
            out["by_iou_type"][iou_type][key] = {"mean": mean, "std": std, "n": len(by_type[iou_type][key])}
        if include_fixed_threshold and any(ft_by_type[iou_type][k] for k in FIXED_THRESHOLD_STAT_KEYS):
            out["by_iou_type"][iou_type]["fixed_threshold"] = {}
            for key in FIXED_THRESHOLD_STAT_KEYS:
                mean, std = _mean_std(ft_by_type[iou_type][key])
                out["by_iou_type"][iou_type]["fixed_threshold"][key] = {
                    "mean": mean,
                    "std": std,
                    "n": len(ft_by_type[iou_type][key]),
                }
    return out


def write_aggregate_json(aggregate: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2)


def append_summary_csv_row(
    csv_path: Path,
    *,
    method: str,
    k_shot: int,
    aggregate: Dict[str, Any],
    iou_types: Sequence[str],
    stat_keys: Sequence[str] = DEFAULT_AGGREGATE_STAT_KEYS,
    include_fixed_threshold: bool = False,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "k_shot", "n_episodes"]
    for iou_type in iou_types:
        for key in stat_keys:
            fieldnames.extend([f"{iou_type}_{key}_mean", f"{iou_type}_{key}_std"])
        if include_fixed_threshold:
            for key in FIXED_THRESHOLD_STAT_KEYS:
                fieldnames.extend([f"{iou_type}_ft_{key}_mean", f"{iou_type}_ft_{key}_std"])

    row: Dict[str, Any] = {
        "method": method,
        "k_shot": k_shot,
        "n_episodes": aggregate.get("n_episodes", 0),
    }
    for iou_type in iou_types:
        block = (aggregate.get("by_iou_type") or {}).get(iou_type) or {}
        for key in stat_keys:
            cell = block.get(key) or {}
            row[f"{iou_type}_{key}_mean"] = cell.get("mean", float("nan"))
            row[f"{iou_type}_{key}_std"] = cell.get("std", float("nan"))
        if include_fixed_threshold:
            ft_block = block.get("fixed_threshold") or {}
            for key in FIXED_THRESHOLD_STAT_KEYS:
                cell = ft_block.get(key) or {}
                row[f"{iou_type}_ft_{key}_mean"] = cell.get("mean", float("nan"))
                row[f"{iou_type}_ft_{key}_std"] = cell.get("std", float("nan"))

    write_header = not csv_path.is_file()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
