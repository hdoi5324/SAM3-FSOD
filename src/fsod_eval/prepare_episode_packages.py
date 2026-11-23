#!/usr/bin/env python3
"""
Prepare NTTT / FSOD-VFM episode packages without running SAM3.

Builds the same support/test split and K-shot episodes as ``fsod_eval.cli``, then writes
``outputs/episode_packages/.../k{K}_seed{S}/`` directly (no GPU, no method inference).

Example (new machine, annotation set 13393)::

    uv run fsod-prepare-episode-packages \\
      -c configs/fsod_eval/episodic_13393.yaml \\
      --out-dir outputs/episode_packages/13393

Optional: verify the split matches a reference digest from another machine::

    uv run fsod-prepare-episode-packages \\
      -c configs/fsod_eval/episodic_13393.yaml \\
      --out-dir outputs/episode_packages/13393 \\
      --ref outputs/episode_packages/13393/split_digest.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from coco_eval.io import write_coco_json
from fsod_eval.episodic_split import build_split_from_episodic_config
from fsod_eval.export_episode_packages import export_episode_package_direct
from fsod_eval.sample_support import sample_k_shot_support
from fsod_eval.verify_split import compare_digests, digest_split_dir
from sam3_exemplar.cli_config import (
    load_config_file,
    parse_kv_override,
    set_by_dotted_key,
)


def _resolve_images_dir(config: Dict[str, Any], override: Optional[Path]) -> Optional[Path]:
    if override is not None:
        p = override.expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"--images-dir is not a directory: {p}")
        return p
    raw = (config.get("dataset") or {}).get("images_dir")
    if not raw:
        return None
    p = Path(str(raw)).expanduser()
    if p.is_absolute() and p.is_dir():
        return p.resolve()
    cwd_cand = (Path.cwd() / p).resolve()
    if cwd_cand.is_dir():
        return cwd_cand
    raise FileNotFoundError(
        f"Could not resolve dataset.images_dir={raw!r} from {Path.cwd()}. "
        "Pass --images-dir explicitly."
    )


def prepare_episode_packages(
    config: Dict[str, Any],
    *,
    out_dir: Path,
    images_dir: Optional[Path] = None,
    k_shots: Optional[Sequence[int]] = None,
    seeds: Optional[Sequence[int]] = None,
    symlink_images: bool = True,
    resume: bool = False,
    ref_digest_path: Optional[Path] = None,
    allow_k_mismatch: bool = False,
) -> Dict[str, Any]:
    evaluate = config.get("evaluate") or {}
    k_list = [int(k) for k in (k_shots if k_shots is not None else evaluate.get("k_shots", [5]))]
    seed_list = [int(s) for s in (seeds if seeds is not None else evaluate.get("seeds", [0]))]
    if not k_list or not seed_list:
        raise ValueError("k_shots and seeds must be non-empty")

    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    staging_dir = out_dir / "_staging"
    split_dir = staging_dir / "split"
    split_dir.mkdir(parents=True, exist_ok=True)

    support_pool, test_gt, manifest = build_split_from_episodic_config(
        config,
        out_split_dir=split_dir,
        resume=resume,
    )

    with (staging_dir / "episodic_config.yaml").open("w", encoding="utf-8") as fp:
        yaml.safe_dump(config, fp)
    write_coco_json(support_pool, split_dir / "support_pool.json")
    write_coco_json(test_gt, split_dir / "test_gt.json")
    with (split_dir / "split_manifest.json").open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
        fp.write("\n")
    shutil.copy2(staging_dir / "episodic_config.yaml", out_dir / "episodic_config.yaml")
    shutil.copytree(split_dir, out_dir / "split", dirs_exist_ok=True)

    split_digest = digest_split_dir(out_dir / "split")
    with (out_dir / "split_digest.json").open("w", encoding="utf-8") as fp:
        json.dump(split_digest, fp, indent=2)
        fp.write("\n")

    if ref_digest_path is not None:
        with ref_digest_path.expanduser().open("r", encoding="utf-8") as fp:
            ref_digest = json.load(fp)
        ok, messages = compare_digests([ref_digest, split_digest])
        print("\n".join(messages))
        if not ok:
            raise SystemExit(
                "[fsod_eval] Split digest mismatch vs --ref; "
                "check COCO export and episodic config match the reference machine."
            )
        print("[fsod_eval] Split digest matches --ref")

    resolved_images = _resolve_images_dir(config, images_dir)
    packages: List[Dict[str, Any]] = []

    for k_shot in k_list:
        for seed in seed_list:
            pkg_dir = out_dir / f"k{k_shot}_seed{seed}"
            support, selected_ids = sample_k_shot_support(
                support_pool, k_shot=k_shot, seed=seed
            )
            prov = export_episode_package_direct(
                support=support,
                test_gt=test_gt,
                selected_ids=selected_ids,
                out_dir=pkg_dir,
                k=k_shot,
                seed=seed,
                episodic_cfg=config,
                staging_dir=staging_dir,
                images_dir=resolved_images,
                symlink_images=symlink_images,
                split_manifest=manifest,
                resume=resume,
                allow_k_mismatch=allow_k_mismatch,
            )
            packages.append(prov)
            print(
                f"Wrote {pkg_dir}  (k={k_shot}, seed={seed})  "
                f"support={prov['hashes']['support.json'][:12]}…"
            )

    index = {
        "schema": "fsod_eval_episode_packages_index_v1",
        "prepared_without_sam3": True,
        "staging_dir": str(staging_dir.resolve()),
        "out_dir": str(out_dir),
        "n_packages": len(packages),
        "split_digest": split_digest,
        "packages": [
            {
                "k_shot": p["k_shot"],
                "seed": p["seed"],
                "package_dir": str(out_dir / f"k{p['k_shot']}_seed{p['seed']}"),
                "cat_names_csv": p["cat_names_csv"],
                "support_sha256": p["hashes"]["support.json"],
                "test_gt_sha256": p["hashes"]["test_gt.json"],
            }
            for p in packages
        ],
    }
    with (out_dir / "index.json").open("w", encoding="utf-8") as fp:
        json.dump(index, fp, indent=2)
        fp.write("\n")

    print(f"[fsod_eval] Prepared {len(packages)} package(s) under {out_dir}")
    print(f"[fsod_eval] Split digest: {out_dir / 'split_digest.json'}")
    print(f"[fsod_eval] Index: {out_dir / 'index.json'}")
    return index


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-c",
        "--config",
        required=True,
        help="Episodic YAML config (same as fsod-eval).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Package root, e.g. outputs/episode_packages/13393",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override config with key=value (same as fsod-eval).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Override dataset.images_dir (recommended on a new machine).",
    )
    parser.add_argument(
        "--k",
        type=int,
        action="append",
        dest="k_shots",
        help="Export only these k-shot values (default: evaluate.k_shots).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        dest="seeds",
        help="Export only these episode seeds (default: evaluate.seeds).",
    )
    parser.add_argument(
        "--ref",
        type=Path,
        default=None,
        help="Reference split_digest.json; exit non-zero if split differs.",
    )
    parser.add_argument(
        "--no-symlink-images",
        action="store_true",
        help="Do not create package images/ symlinks.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing split/ and skip packages whose provenance.json exists.",
    )
    parser.add_argument(
        "--allow-k-mismatch",
        action="store_true",
        help=(
            "Export even when a class has fewer (or more) than k support boxes "
            "(e.g. official CDFSOD clipart1k 10-shot with 7 motorbike exemplars)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config_file(args.config)
    for raw in args.set:
        key, val = parse_kv_override(raw)
        set_by_dotted_key(config, key, val)

    prepare_episode_packages(
        config,
        out_dir=args.out_dir,
        images_dir=args.images_dir,
        k_shots=args.k_shots,
        seeds=args.seeds,
        symlink_images=not args.no_symlink_images,
        resume=args.resume,
        ref_digest_path=args.ref,
        allow_k_mismatch=args.allow_k_mismatch,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
