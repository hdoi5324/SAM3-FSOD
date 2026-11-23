#!/usr/bin/env python3
"""
Export fsod_eval episode package(s) for external few-shot runners (NTTT, FSOD-VFM, etc.).

The package is the shared source of truth for fair comparison: the same ``support.json``
and ``test_gt.json`` that SAM3 used, plus provenance hashes and example run commands.

By default, every ``*/k*/seed*/support.json`` under ``--run-dir`` is discovered and one
package is written per unique ``(k, seed)``. Methods share the same split and the same
K-shot support for a given seed, so ``--method`` is not required.

Examples::

    # Export all (k, seed) episodes found under the run
    uv run fsod-export-episode-packages \\
      --run-dir outputs/fsod_eval_13393/20260717-144315_13393 \\
      --out-dir outputs/episode_packages/13393

    # Single episode: both --k and --seed → write directly to --out-dir
    uv run fsod-export-episode-packages \\
      --run-dir outputs/fsod_eval_13393/20260717-144315_13393 \\
      --k 5 --seed 10042 \\
      --out-dir outputs/episode_packages/13393/k5_seed10042
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


_K_DIR_RE = re.compile(r"^k(\d+)$")
_SEED_DIR_RE = re.compile(r"^seed(\d+)$")


@dataclass(frozen=True)
class EpisodeRef:
    method: str
    k: int
    seed: int
    episode_dir: Path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def _resolve_images_dir(run_dir: Path, episodic_cfg: Dict[str, Any]) -> Optional[Path]:
    raw = (episodic_cfg.get("dataset") or {}).get("images_dir")
    if not raw:
        return None
    p = Path(str(raw)).expanduser()
    if p.is_absolute() and p.is_dir():
        return p.resolve()
    cwd_cand = (Path.cwd() / p).resolve()
    if cwd_cand.is_dir():
        return cwd_cand
    for parent in [run_dir, *run_dir.parents]:
        cand = (parent / p).resolve()
        if cand.is_dir():
            return cand
        if (parent / "outputs").is_dir():
            cand2 = (parent / p).resolve()
            if cand2.is_dir():
                return cand2
    return p.resolve()


def _ann_counts_by_category(support: Dict[str, Any]) -> Dict[int, int]:
    c: Counter[int] = Counter()
    for ann in support.get("annotations", []):
        c[int(ann["category_id"])] += 1
    return dict(c)


def _category_meta(support: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for cat in support.get("categories", []):
        out.append(
            {
                "id": int(cat["id"]),
                "name": str(cat.get("name", cat["id"])),
                "supercategory": cat.get("supercategory", ""),
            }
        )
    return out


def _parse_k_seed_from_episode_dir(episode_dir: Path) -> Tuple[str, int, int]:
    """Return ``(method, k, seed)`` from ``.../<method>/k{K}/seed{S}/``."""
    seed_m = _SEED_DIR_RE.match(episode_dir.name)
    k_m = _K_DIR_RE.match(episode_dir.parent.name)
    if not seed_m or not k_m:
        raise ValueError(f"Not an episode dir (expected .../method/kN/seedM): {episode_dir}")
    method = episode_dir.parent.parent.name
    return method, int(k_m.group(1)), int(seed_m.group(1))


def discover_episodes(
    run_dir: Path,
    *,
    method: Optional[str] = None,
    k: Optional[int] = None,
    seed: Optional[int] = None,
) -> List[EpisodeRef]:
    """
    Find episode dirs with ``support.json`` under ``run_dir``.

    Layout: ``<run>/<method>/k{K}/seed{S}/support.json``.
    """
    run_dir = run_dir.expanduser().resolve()
    method_filter = None
    if method:
        method_filter = Path(method).stem if str(method).endswith(".yaml") else Path(method).name

    found: List[EpisodeRef] = []
    for support_path in sorted(run_dir.glob("*/k*/seed*/support.json")):
        episode_dir = support_path.parent
        try:
            meth, kk, ss = _parse_k_seed_from_episode_dir(episode_dir)
        except ValueError:
            continue
        if method_filter is not None and meth != method_filter:
            continue
        if k is not None and kk != int(k):
            continue
        if seed is not None and ss != int(seed):
            continue
        # Skip dirs that are not direct children of run_dir (e.g. nested junk).
        if episode_dir.parent.parent.parent != run_dir:
            continue
        found.append(EpisodeRef(method=meth, k=kk, seed=ss, episode_dir=episode_dir.resolve()))

    if not found:
        raise FileNotFoundError(
            f"No episode dirs with support.json under {run_dir}"
            + (f" (filters method={method!r} k={k} seed={seed})" if method or k or seed else "")
        )
    return found


def dedupe_episodes_by_k_seed(episodes: Sequence[EpisodeRef]) -> List[EpisodeRef]:
    """
    Keep one episode per ``(k, seed)``.

    Support sampling is seeded from the shared pool, so packages for NTTT only need
    unique ``(k, seed)``; method is recorded for provenance only.
    """
    by_key: Dict[Tuple[int, int], EpisodeRef] = {}
    for ep in sorted(episodes, key=lambda e: (e.k, e.seed, e.method)):
        key = (ep.k, ep.seed)
        if key not in by_key:
            by_key[key] = ep
    return [by_key[k] for k in sorted(by_key.keys())]


def find_episode_dir(run_dir: Path, method: str, k: int, seed: int) -> Path:
    """Locate ``<run>/<method>/k{k}/seed{seed}/`` (method may be a basename or path)."""
    eps = discover_episodes(run_dir, method=method, k=k, seed=seed)
    if len(eps) == 1:
        return eps[0].episode_dir
    raise FileNotFoundError(
        f"Ambiguous episode dirs for method={method!r} k={k} seed={seed}: "
        f"{[str(e.episode_dir) for e in eps]}"
    )


def _require_k_shot_counts(
    counts: Dict[int, int],
    k: int,
    *,
    allow_k_mismatch: bool,
    source: str = "support",
) -> None:
    """Refuse (or warn) when a class does not have exactly ``k`` support boxes."""
    mismatches = [(cat_id, n) for cat_id, n in sorted(counts.items()) if n != k]
    if not mismatches:
        return
    detail = ", ".join(f"category_id={cat_id} has {n}" for cat_id, n in mismatches)
    msg = f"{source} expected k={k} per class; {detail}."
    if allow_k_mismatch:
        print(f"[fsod_eval] WARNING: {msg} Exporting anyway (--allow-k-mismatch).")
        return
    raise ValueError(f"{msg} Refuse to export a mismatched episode package.")


def export_episode_package_direct(
    *,
    support: Dict[str, Any],
    test_gt: Dict[str, Any],
    selected_ids: Sequence[int],
    out_dir: Path,
    k: int,
    seed: int,
    episodic_cfg: Dict[str, Any],
    staging_dir: Path,
    images_dir: Optional[Path] = None,
    symlink_images: bool = True,
    split_manifest: Optional[Dict[str, Any]] = None,
    resume: bool = False,
    allow_k_mismatch: bool = False,
) -> Dict[str, Any]:
    """Write one episode package from in-memory COCO dicts (no SAM3 run required)."""
    out_dir = out_dir.expanduser().resolve()
    staging_dir = staging_dir.expanduser().resolve()
    provenance_path = out_dir / "provenance.json"
    if resume and provenance_path.is_file():
        print(f"[fsod_eval] Resume: using existing package {out_dir}")
        return _load_json(provenance_path)

    counts = _ann_counts_by_category(support)
    _require_k_shot_counts(
        counts, k, allow_k_mismatch=allow_k_mismatch, source="support"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    support_dst = out_dir / "support.json"
    test_dst = out_dir / "test_gt.json"
    _write_json(support_dst, support)
    _write_json(test_dst, test_gt)
    _write_json(out_dir / "selected_ann_ids.json", [int(x) for x in selected_ids])

    manifest_src = staging_dir / "split" / "split_manifest.json"
    if split_manifest is not None:
        _write_json(out_dir / "split_manifest.json", split_manifest)
    elif manifest_src.is_file():
        shutil.copy2(manifest_src, out_dir / "split_manifest.json")

    episodic_cfg_path = staging_dir / "episodic_config.yaml"
    if episodic_cfg_path.is_file():
        shutil.copy2(episodic_cfg_path, out_dir / "episodic_config.yaml")

    n_segm = sum(1 for a in support.get("annotations", []) if a.get("segmentation"))
    support_for_nttt = support_dst
    if n_segm == len(support.get("annotations", [])) and n_segm > 0:
        support_with_segm = out_dir / "support_with_segm.json"
        shutil.copy2(support_dst, support_with_segm)
        support_for_nttt = support_with_segm

    resolved_images = images_dir
    if resolved_images is None:
        resolved_images = _resolve_images_dir(staging_dir, episodic_cfg)

    images_link = out_dir / "images"
    if resolved_images is not None and resolved_images.is_dir():
        if images_link.exists() or images_link.is_symlink():
            if images_link.is_symlink() or images_link.is_file():
                images_link.unlink()
            else:
                shutil.rmtree(images_link)
        if symlink_images:
            os.symlink(resolved_images, images_link, target_is_directory=True)

    cats = _category_meta(support)
    cat_names = [c["name"] for c in cats]
    cat_names_csv = ",".join(cat_names)

    has_k_mismatch = any(v != k for v in counts.values())
    provenance = {
        "schema": "fsod_eval_episode_package_v1",
        "prepared_without_sam3": True,
        "staging_dir": str(staging_dir),
        "method": "sampled",
        "k_shot": int(k),
        "seed": int(seed),
        "allow_k_mismatch": bool(allow_k_mismatch or has_k_mismatch),
        "split_seed": (episodic_cfg.get("dataset") or {}).get("split_seed"),
        "support_image_frac": (episodic_cfg.get("dataset") or {}).get("support_image_frac"),
        "category_ids": (episodic_cfg.get("dataset") or {}).get("category_ids"),
        "categories": cats,
        "cat_names_csv": cat_names_csv,
        "category_num": len(cats),
        "ann_counts_by_category_id": {str(k_): v for k_, v in sorted(counts.items())},
        "n_support_annotations": len(support.get("annotations", [])),
        "n_support_images": len(support.get("images", [])),
        "n_test_images": len(test_gt.get("images", [])),
        "n_test_annotations": len(test_gt.get("annotations", [])),
        "support_has_segmentation_for_all_anns": n_segm == len(support.get("annotations", []))
        and n_segm > 0,
        "images_dir": str(resolved_images) if resolved_images is not None else None,
        "hashes": {
            "support.json": _sha256_file(support_dst),
            "test_gt.json": _sha256_file(test_dst),
        },
        "selected_ann_ids": [int(x) for x in selected_ids],
        "files": {
            "support": "support.json",
            "support_for_nttt": support_for_nttt.name,
            "test_gt": "test_gt.json",
            "images_symlink": "images" if images_link.is_symlink() else None,
        },
    }
    _write_json(out_dir / "provenance.json", provenance)

    nttt_cmd = (
        f'./scripts/run_episodic_coco_package.sh \\\n'
        f'  --package-dir "{out_dir}" \\\n'
        f'  --devices 0 \\\n'
        f'  --cat-names "{cat_names_csv}" \\\n'
        f'  --shot {k}'
    )
    if allow_k_mismatch or has_k_mismatch:
        nttt_cmd += " \\\n  --allow-k-mismatch"
    (out_dir / "nttt_command.txt").write_text(nttt_cmd + "\n", encoding="utf-8")
    return provenance


def export_episode_package(
    run_dir: Path,
    *,
    method: str,
    k: int,
    seed: int,
    out_dir: Path,
    images_dir: Optional[Path] = None,
    symlink_images: bool = True,
    episode_dir: Optional[Path] = None,
    allow_k_mismatch: bool = False,
) -> Dict[str, Any]:
    run_dir = run_dir.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    if episode_dir is None:
        episode_dir = find_episode_dir(run_dir, method, k, seed)
    else:
        episode_dir = episode_dir.expanduser().resolve()

    support_src = episode_dir / "support.json"
    selected_src = episode_dir / "selected_ann_ids.json"
    test_src = run_dir / "split" / "test_gt.json"
    manifest_src = run_dir / "split" / "split_manifest.json"
    episodic_cfg_path = run_dir / "episodic_config.yaml"

    for required in (support_src, test_src):
        if not required.is_file():
            raise FileNotFoundError(f"Missing required file: {required}")

    support = _load_json(support_src)
    test_gt = _load_json(test_src)
    selected_ids: List[int] = []
    if selected_src.is_file():
        selected_ids = [int(x) for x in _load_json(selected_src)]

    support_ann_ids = {int(a["id"]) for a in support.get("annotations", [])}
    if selected_ids and not set(selected_ids).issubset(support_ann_ids):
        missing = sorted(set(selected_ids) - support_ann_ids)
        raise ValueError(
            f"selected_ann_ids.json has ids not present in support.json: {missing[:10]}"
        )

    counts = _ann_counts_by_category(support)
    _require_k_shot_counts(
        counts, k, allow_k_mismatch=allow_k_mismatch, source="support.json"
    )

    episodic_cfg: Dict[str, Any] = {}
    if episodic_cfg_path.is_file():
        try:
            import yaml  # type: ignore

            with episodic_cfg_path.open("r", encoding="utf-8") as f:
                episodic_cfg = yaml.safe_load(f) or {}
        except Exception:
            episodic_cfg = {}

    resolved_images = images_dir
    if resolved_images is None:
        resolved_images = _resolve_images_dir(run_dir, episodic_cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    support_dst = out_dir / "support.json"
    test_dst = out_dir / "test_gt.json"
    shutil.copy2(support_src, support_dst)
    shutil.copy2(test_src, test_dst)
    if selected_src.is_file():
        shutil.copy2(selected_src, out_dir / "selected_ann_ids.json")
    if manifest_src.is_file():
        shutil.copy2(manifest_src, out_dir / "split_manifest.json")
    if episodic_cfg_path.is_file():
        shutil.copy2(episodic_cfg_path, out_dir / "episodic_config.yaml")

    n_segm = sum(1 for a in support.get("annotations", []) if a.get("segmentation"))
    support_for_nttt = support_dst
    if n_segm == len(support.get("annotations", [])) and n_segm > 0:
        support_with_segm = out_dir / "support_with_segm.json"
        shutil.copy2(support_dst, support_with_segm)
        support_for_nttt = support_with_segm

    images_link = out_dir / "images"
    if resolved_images is not None and resolved_images.is_dir():
        if images_link.exists() or images_link.is_symlink():
            if images_link.is_symlink() or images_link.is_file():
                images_link.unlink()
            else:
                shutil.rmtree(images_link)
        if symlink_images:
            os.symlink(resolved_images, images_link, target_is_directory=True)

    cats = _category_meta(support)
    cat_names = [c["name"] for c in cats]
    cat_names_csv = ",".join(cat_names)

    has_k_mismatch = any(v != k for v in counts.values())
    provenance = {
        "schema": "fsod_eval_episode_package_v1",
        "run_dir": str(run_dir),
        "episode_dir": str(episode_dir),
        "method": Path(method).name,
        "k_shot": int(k),
        "seed": int(seed),
        "allow_k_mismatch": bool(allow_k_mismatch or has_k_mismatch),
        "split_seed": (episodic_cfg.get("dataset") or {}).get("split_seed"),
        "support_image_frac": (episodic_cfg.get("dataset") or {}).get("support_image_frac"),
        "category_ids": (episodic_cfg.get("dataset") or {}).get("category_ids"),
        "categories": cats,
        "cat_names_csv": cat_names_csv,
        "category_num": len(cats),
        "ann_counts_by_category_id": {str(k_): v for k_, v in sorted(counts.items())},
        "n_support_annotations": len(support.get("annotations", [])),
        "n_support_images": len(support.get("images", [])),
        "n_test_images": len(test_gt.get("images", [])),
        "n_test_annotations": len(test_gt.get("annotations", [])),
        "support_has_segmentation_for_all_anns": n_segm == len(support.get("annotations", []))
        and n_segm > 0,
        "images_dir": str(resolved_images) if resolved_images is not None else None,
        "hashes": {
            "support.json": _sha256_file(support_dst),
            "test_gt.json": _sha256_file(test_dst),
            "source_support.json": _sha256_file(support_src),
            "source_test_gt.json": _sha256_file(test_src),
        },
        "selected_ann_ids": selected_ids,
        "files": {
            "support": "support.json",
            "support_for_nttt": support_for_nttt.name,
            "test_gt": "test_gt.json",
            "images_symlink": "images" if images_link.is_symlink() else None,
        },
    }
    _write_json(out_dir / "provenance.json", provenance)

    nttt_cmd = (
        f'./scripts/run_episodic_coco_package.sh \\\n'
        f'  --package-dir "{out_dir}" \\\n'
        f'  --devices 0 \\\n'
        f'  --cat-names "{cat_names_csv}" \\\n'
        f'  --shot {k}'
    )
    if allow_k_mismatch or has_k_mismatch:
        nttt_cmd += " \\\n  --allow-k-mismatch"
    (out_dir / "nttt_command.txt").write_text(nttt_cmd + "\n", encoding="utf-8")

    return provenance


def _default_package_subdir(ep: EpisodeRef) -> str:
    return f"k{ep.k}_seed{ep.seed}"


def export_all_episodes(
    run_dir: Path,
    out_root: Path,
    *,
    method: Optional[str] = None,
    k: Optional[int] = None,
    seed: Optional[int] = None,
    images_dir: Optional[Path] = None,
    symlink_images: bool = True,
    one_per_k_seed: bool = True,
    allow_k_mismatch: bool = False,
) -> List[Dict[str, Any]]:
    """Discover and export episode packages under ``out_root/k{K}_seed{S}/``."""
    run_dir = run_dir.expanduser().resolve()
    out_root = out_root.expanduser().resolve()
    episodes = discover_episodes(run_dir, method=method, k=k, seed=seed)
    if one_per_k_seed:
        episodes = dedupe_episodes_by_k_seed(episodes)

    results: List[Dict[str, Any]] = []
    for ep in episodes:
        pkg_dir = out_root / _default_package_subdir(ep)
        prov = export_episode_package(
            run_dir,
            method=ep.method,
            k=ep.k,
            seed=ep.seed,
            out_dir=pkg_dir,
            images_dir=images_dir,
            symlink_images=symlink_images,
            episode_dir=ep.episode_dir,
            allow_k_mismatch=allow_k_mismatch,
        )
        results.append(prov)
        print(
            f"Wrote {pkg_dir}  (k={ep.k}, seed={ep.seed}, method={ep.method})  "
            f"support={prov['hashes']['support.json'][:12]}…"
        )
    index = {
        "run_dir": str(run_dir),
        "out_root": str(out_root),
        "n_packages": len(results),
        "packages": [
            {
                "k_shot": p["k_shot"],
                "seed": p["seed"],
                "method": p["method"],
                "package_dir": str(out_root / _default_package_subdir(
                    EpisodeRef(p["method"], p["k_shot"], p["seed"], Path(p["episode_dir"]))
                )),
                "cat_names_csv": p["cat_names_csv"],
                "support_sha256": p["hashes"]["support.json"],
                "test_gt_sha256": p["hashes"]["test_gt.json"],
            }
            for p in results
        ],
    }
    _write_json(out_root / "index.json", index)
    print(f"Wrote index: {out_root / 'index.json'} ({len(results)} package(s))")
    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="fsod_eval run directory containing split/ and <method>/k*/seed*/",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help=(
            "Destination: parent directory for auto-export (writes k{K}_seed{S}/ subdirs), "
            "or a single package directory when --k and --seed are both set"
        ),
    )
    p.add_argument(
        "--method",
        type=str,
        default=None,
        help="Optional filter: only episodes under this method subdirectory",
    )
    p.add_argument(
        "--k",
        type=int,
        default=None,
        help="Optional filter: only this k-shot (with --seed => single-package legacy mode)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional filter: only this episode seed",
    )
    p.add_argument(
        "--per-method",
        action="store_true",
        help=(
            "Export one package per method×k×seed instead of deduplicating to one "
            "package per (k, seed). Default is one package per (k, seed)."
        ),
    )
    p.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Override images directory (default: dataset.images_dir from episodic_config.yaml)",
    )
    p.add_argument(
        "--no-symlink-images",
        action="store_true",
        help="Do not create out-dir/images symlink (provenance still records images_dir)",
    )
    p.add_argument(
        "--allow-k-mismatch",
        action="store_true",
        help="Export even when a class has fewer (or more) than k support boxes.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    images_dir = args.images_dir.expanduser().resolve() if args.images_dir else None
    symlink_images = not args.no_symlink_images

    # Legacy single-package mode: both k and seed set → write directly to --out-dir.
    single = args.k is not None and args.seed is not None
    if single:
        if args.method is None:
            # Infer method if unique for this k/seed.
            eps = discover_episodes(args.run_dir, k=args.k, seed=args.seed)
            eps = dedupe_episodes_by_k_seed(eps) if not args.per_method else eps
            if len(eps) != 1 and args.method is None and args.per_method:
                raise SystemExit(
                    f"Multiple methods for k={args.k} seed={args.seed}; pass --method "
                    f"or omit --per-method. Found: {[e.method for e in eps]}"
                )
            method = eps[0].method
            episode_dir = eps[0].episode_dir
        else:
            method = args.method
            episode_dir = None
        prov = export_episode_package(
            args.run_dir,
            method=method,
            k=int(args.k),
            seed=int(args.seed),
            out_dir=args.out_dir,
            images_dir=images_dir,
            symlink_images=symlink_images,
            episode_dir=episode_dir,
            allow_k_mismatch=args.allow_k_mismatch,
        )
        print(f"Wrote episode package to {args.out_dir.resolve()}")
        print(f"  support sha256: {prov['hashes']['support.json']}")
        print(f"  test_gt sha256: {prov['hashes']['test_gt.json']}")
        print(f"  categories: {prov['cat_names_csv']} (category_num={prov['category_num']})")
        print(f"  NTTT command saved to {Path(args.out_dir) / 'nttt_command.txt'}")
        print((Path(args.out_dir) / "nttt_command.txt").read_text(encoding="utf-8").rstrip())
        return

    if (args.k is None) ^ (args.seed is None):
        # One of k/seed set: still batch mode with that filter.
        pass

    export_all_episodes(
        args.run_dir,
        args.out_dir,
        method=args.method,
        k=args.k,
        seed=args.seed,
        images_dir=images_dir,
        symlink_images=symlink_images,
        one_per_k_seed=not args.per_method,
        allow_k_mismatch=args.allow_k_mismatch,
    )


if __name__ == "__main__":
    main()
