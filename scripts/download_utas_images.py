#!/usr/bin/env python3
"""Download the UTAS sponges (set 20054) images into datasets/utas_sponges_20054/images/.

The images themselves are not in this repo (they are hosted externally;
see ``datasets/README.md``). This script
takes a list of download links and fetches exactly the images named in the
committed COCO annotations, so the result lines up with
``episode_packages/utas_sponges_20054/`` and
``configs/fsod_eval/episodic_utas_sponges_20054.yaml``.

The link list defaults to the committed
``datasets/utas_sponges_20054/media_collection.csv`` (media collection
export; public IMOS S3 links in its ``path_best`` column, one row
per annotated image), so a fresh clone can simply run the script with no
arguments. Other lists are accepted too:

* a CSV with a ``url`` (or ``path_best``/``path``/``link``) column, and
  optionally a ``file_name`` column, or
* a plain text file, one URL per line (the file name is taken from the URL
  path, so links should end in the image file name, e.g. ``.../PR_20161013_012603_761_LC16.jpg``).

Do not commit link lists whose URLs are signed/expiring or carry tokens.

Usage::

    python scripts/download_utas_images.py
    python scripts/download_utas_images.py --list ~/other_urls.txt --dry-run
    python scripts/download_utas_images.py --workers 16

Existing non-empty files are skipped (re-runs resume where they left off).
Stdlib only -- no extra dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIST = REPO_ROOT / "datasets/utas_sponges_20054/media_collection.csv"
DEFAULT_ANNOTATIONS = REPO_ROOT / "datasets/utas_sponges_20054/annotations/annotations_coco.json"
DEFAULT_OUT_DIR = REPO_ROOT / "datasets/utas_sponges_20054/images"


def read_link_list(path: Path) -> dict[str, str]:
    """Return {file_name: url} from a CSV (url[/file_name] columns) or txt list."""
    links: dict[str, str] = {}
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = {name.lower(): name for name in reader.fieldnames or []}
            url_field = next((fields[a] for a in ("url", "path_best", "path", "link", "href")
                              if a in fields), None)
            if url_field is None:
                raise SystemExit(f"{path}: CSV needs a url/path_best column (found {reader.fieldnames})")
            for row in reader:
                url = (row[url_field] or "").strip()
                if not url:
                    continue
                name = ""
                if "file_name" in fields:
                    name = (row[fields["file_name"]] or "").strip()
                links[name or name_from_url(url)] = url
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            url = line.strip()
            if url and not url.startswith("#"):
                links[name_from_url(url)] = url
    return links


def name_from_url(url: str) -> str:
    name = Path(unquote(urlparse(url).path)).name
    if not name:
        raise SystemExit(f"Cannot derive a file name from URL: {url}")
    return name


def download_one(url: str, dest: Path, headers: dict[str, str], overwrite: bool) -> str:
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return "skipped"
    req = urllib.request.Request(url, headers={"User-Agent": "sam3-fsod-download", **headers})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    if tmp.stat().st_size == 0:
        tmp.unlink()
        raise ValueError(f"empty download: {url}")
    tmp.replace(dest)
    return "downloaded"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, default=DEFAULT_LIST, help="CSV (url column) or txt (one URL per line)")
    ap.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS,
                    help="COCO annotations whose images[] define the expected file names")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--header", action="append", default=[], metavar="NAME:VALUE",
                    help="Extra HTTP header, repeatable (e.g. for an auth token)")
    ap.add_argument("--overwrite", action="store_true", help="Re-download existing files")
    ap.add_argument("--dry-run", action="store_true", help="Report what would be downloaded; fetch nothing")
    args = ap.parse_args(argv)

    if not args.list.is_file():
        raise SystemExit(f"Link list not found: {args.list}")
    links = read_link_list(args.list)

    expected: set[str] | None = None
    if args.annotations.is_file():
        coco = json.loads(args.annotations.read_text(encoding="utf-8"))
        expected = {img["file_name"] for img in coco.get("images", [])}
        missing_links = sorted(expected - links.keys())
        extra = sorted(links.keys() - expected)
        if extra:
            print(f"[download] ignoring {len(extra)} link(s) not in annotations (e.g. {extra[0]})")
        if missing_links:
            print(f"[download] WARNING: no link for {len(missing_links)} annotated image(s) "
                  f"(e.g. {missing_links[0]})")
        links = {k: v for k, v in links.items() if k in expected}

    headers = {}
    for h in args.header:
        name, _, value = h.partition(":")
        headers[name.strip()] = value.strip()

    print(f"[download] {len(links)} image(s) -> {args.out_dir}"
          + (f" (of {len(expected)} annotated)" if expected is not None else ""))
    if args.dry_run:
        for name in sorted(links):
            dest = args.out_dir / name
            state = "exists, would skip" if dest.exists() and dest.stat().st_size > 0 else "would download"
            print(f"  {name}: {state}")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = {"downloaded": 0, "skipped": 0}
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, url, args.out_dir / name, headers, args.overwrite): name
                   for name, url in sorted(links.items())}
        for i, fut in enumerate(as_completed(futures), 1):
            name = futures[fut]
            try:
                done[fut.result()] += 1
            except Exception as exc:  # keep going; report at the end
                failures.append(f"{name}: {exc}")
            if i % 100 == 0:
                print(f"[download] {i}/{len(futures)} processed...")

    print(f"[download] downloaded {done['downloaded']}, skipped {done['skipped']}, failed {len(failures)}")
    if failures:
        for failure in failures[:10]:
            print(f"[download] FAILED {failure}", file=sys.stderr)
        return 1
    if expected is not None:
        present = {p.name for p in args.out_dir.iterdir() if p.is_file() and p.stat().st_size > 0}
        missing = sorted(expected - present)
        if missing:
            print(f"[download] WARNING: {len(missing)} annotated image(s) still missing "
                  f"(e.g. {missing[0]})", file=sys.stderr)
            return 1
        print(f"[download] all {len(expected)} annotated images present in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
