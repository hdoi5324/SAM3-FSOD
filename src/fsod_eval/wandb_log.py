"""Optional Weights & Biases logging for episodic FSOD eval."""

from __future__ import annotations

from typing import Any, Dict, Optional


def maybe_init_wandb(wandb_cfg: Dict[str, Any], *, run_name: str) -> Any | None:
    if not wandb_cfg or not wandb_cfg.get("enabled"):
        return None
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb.enabled=true but wandb is not installed. "
            "Install with: uv add wandb"
        ) from exc
    return wandb.init(
        project=wandb_cfg.get("project") or "sam3-fsod",
        entity=wandb_cfg.get("entity"),
        name=run_name,
        config=wandb_cfg.get("config") or {},
        reinit=True,
    )


def log_episode(
    run: Any | None,
    *,
    k_shot: int,
    seed: int,
    metrics: Dict[str, Any],
) -> None:
    if run is None:
        return
    payload: Dict[str, float] = {}
    for iou_type, block in metrics.items():
        stats = block.get("stats") or {}
        for key, value in stats.items():
            payload[f"k{k_shot}/seed{seed}/{iou_type}/{key}"] = float(value)
        ft = block.get("fixed_threshold") or {}
        for key in ("precision", "recall", "f1"):
            if key in ft:
                payload[f"k{k_shot}/seed{seed}/{iou_type}/ft_{key}"] = float(ft[key])
    run.log(payload)


def log_aggregate(
    run: Any | None,
    *,
    k_shot: int,
    aggregate: Dict[str, Any],
) -> None:
    if run is None:
        return
    payload: Dict[str, float] = {}
    for iou_type, block in (aggregate.get("by_iou_type") or {}).items():
        for key, cell in block.items():
            if key == "fixed_threshold":
                for ft_key, ft_cell in (cell or {}).items():
                    payload[f"agg/k{k_shot}/{iou_type}/ft_{ft_key}_mean"] = float(
                        ft_cell.get("mean", float("nan"))
                    )
                    payload[f"agg/k{k_shot}/{iou_type}/ft_{ft_key}_std"] = float(
                        ft_cell.get("std", float("nan"))
                    )
            else:
                payload[f"agg/k{k_shot}/{iou_type}/{key}_mean"] = float(cell.get("mean", float("nan")))
                payload[f"agg/k{k_shot}/{iou_type}/{key}_std"] = float(cell.get("std", float("nan")))
    run.log(payload)


def finish_wandb(run: Any | None) -> None:
    if run is None:
        return
    run.finish()
