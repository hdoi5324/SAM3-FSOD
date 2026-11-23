"""Compare fsod_eval support/test splits across machines or runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fsod_eval.episodic_split import build_split_from_episodic_config
from sam3_exemplar.cli_config import (
    load_config_file,
    parse_kv_override,
    set_by_dotted_key,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_split_dir(split_dir: Path) -> Dict[str, Any]:
    """Fingerprint a fsod_eval ``split/`` directory."""
    split_dir = split_dir.expanduser().resolve()
    pool_path = split_dir / "support_pool.json"
    test_path = split_dir / "test_gt.json"
    manifest_path = split_dir / "split_manifest.json"
    missing = [p.name for p in (pool_path, test_path, manifest_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{split_dir} is missing required split file(s): {', '.join(missing)}"
        )

    with manifest_path.open("r", encoding="utf-8") as fp:
        manifest = json.load(fp)

    return {
        "split_dir": str(split_dir),
        "hashes": {
            "support_pool.json": sha256_file(pool_path),
            "test_gt.json": sha256_file(test_path),
        },
        "manifest": {
            "split_seed": manifest.get("split_seed"),
            "support_image_frac": manifest.get("support_image_frac"),
            "mode": manifest.get("mode"),
            "n_support_images": manifest.get("n_support_images"),
            "n_test_images": manifest.get("n_test_images"),
            "n_support_annotations": manifest.get("n_support_annotations"),
            "n_test_annotations": manifest.get("n_test_annotations"),
            "support_image_ids": manifest.get("support_image_ids"),
            "test_image_ids": manifest.get("test_image_ids"),
        },
    }


def compare_digests(
    digests: Sequence[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """Return ``(all_match, messages)``."""
    if len(digests) < 2:
        return True, ["Only one digest provided; nothing to compare."]

    ref = digests[0]
    messages: List[str] = []
    ok = True

    def _report(label: str, a: Any, b: Any) -> None:
        nonlocal ok
        if a == b:
            messages.append(f"  match: {label}")
        else:
            ok = False
            messages.append(f"  DIFF:  {label}")
            messages.append(f"         ref={a!r}")
            messages.append(f"         cmp={b!r}")

    for other in digests[1:]:
        messages.append(
            f"Compare ref={ref['split_dir']} vs {other['split_dir']}"
        )
        for fname, ref_hash in ref["hashes"].items():
            _report(fname, ref_hash, other["hashes"].get(fname))
        for key in (
            "split_seed",
            "support_image_frac",
            "n_support_images",
            "n_test_images",
            "n_support_annotations",
            "n_test_annotations",
            "support_image_ids",
            "test_image_ids",
        ):
            _report(
                f"manifest.{key}",
                ref["manifest"].get(key),
                other["manifest"].get(key),
            )

    return ok, messages


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fingerprint or compare fsod_eval support/test splits. "
            "Use the same episodic config and COCO inputs on each machine, then "
            "compare SHA-256 hashes of split/support_pool.json and split/test_gt.json."
        ),
    )
    parser.add_argument(
        "split_dirs",
        nargs="*",
        help="One or more paths to a fsod_eval run's split/ directory.",
    )
    parser.add_argument(
        "-c",
        "--config",
        help="Episodic YAML config. Rebuilds the split (no inference) and prints its digest.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override config with key=value (same as fsod-eval).",
    )
    parser.add_argument(
        "--ref",
        help="Reference digest JSON from another machine. Exits non-zero if any digest differs.",
    )
    parser.add_argument(
        "--write-digest",
        help="Write the first digest JSON to this path (for sharing as a reference).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    digests: List[Dict[str, Any]] = []

    if args.config:
        config = load_config_file(args.config)
        for raw in args.set:
            key, val = parse_kv_override(raw)
            set_by_dotted_key(config, key, val)
        with tempfile.TemporaryDirectory(prefix="fsod_split_verify_") as tmp:
            split_dir = Path(tmp) / "split"
            build_split_from_episodic_config(config, out_split_dir=split_dir)
            digests.append(digest_split_dir(split_dir))

    for raw in args.split_dirs:
        digests.append(digest_split_dir(Path(raw)))

    if args.ref:
        with Path(args.ref).expanduser().open("r", encoding="utf-8") as fp:
            ref_digest = json.load(fp)
        digests.insert(0, ref_digest)

    if not digests:
        raise SystemExit(
            "Provide split/ directory path(s) and/or --config to build a split digest."
        )

    print(json.dumps(digests[0], indent=2))
    if args.write_digest:
        out = Path(args.write_digest).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fp:
            json.dump(digests[0], fp, indent=2)
            fp.write("\n")
        print(f"[fsod_eval] Wrote digest to {out.resolve()}")

    if len(digests) >= 2:
        ok, messages = compare_digests(digests)
        print("\n".join(messages))
        if ok:
            print("[fsod_eval] Split check: OK (all digests match)")
            return 0
        print("[fsod_eval] Split check: MISMATCH")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
