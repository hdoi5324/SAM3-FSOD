# Architecture & maintenance

## Maintaining this repo — which files to edit where

| Files | Edit in | Why |
|---|---|---|
| `src/`, `configs/fsod_eval/`, `scripts/run_sam3_episode_package.py`, `scripts/ablate_dino_score_alpha.py`, `tests/` | **Development repo only** | Exported copies; hand-edits here are overwritten by the next export |
| `README.md`, `REPRODUCING.md`, this file, `pyproject.toml`, `datasets/README.md`, `.github/` | **This repo (SAM3-FSOD)** | Public-repo-only files; the export never touches them |
| `LICENSE`, `CITATION.cff` | **Development repo only** | Synced verbatim by the export (like the code) |
| `episode_packages/` | Development repo (Phase-4 strip/sanitise export) | Frozen benchmark data whose hashes must stay reproducible |

Workflow: change code in the development repo → run the export script →
review the diff here (`git diff`) → commit here. Never fix a bug by editing
`src/` in this repo; the fix would silently vanish on the next export.

## Where this repo comes from

SAM3-FSOD is a **one-way export** of the public core of a private development
repository (ExemplarSegmentation), where ongoing ablations and dataset-specific
workflows live. The development repository is canonical: fixes are made there
and pushed here with:

```bash
# in the development repository
uv run python scripts/export_to_sam3_fsod.py --target /path/to/SAM3-FSOD
```

The export reads `sync_manifest.txt` (the list of public files), copies them,
applies the small documented transforms in that script (private adapter code
removed, adapter-named helpers given generic names, public
`sam3_exemplar/__init__.py`), and fails if any private reference
(`squidle`, `sqapi`, `sqbot`) remains in `src/` or `scripts/`. Do not edit the
copied files here directly — edit them in the development repository and
re-export. Files owned by this repo (README, `pyproject.toml`, CI, docs) are
not touched by the export.

## Core boundaries

- `sam3_exemplar/` + `sam3_override/`: SAM3 exemplar encoding/detection.
  Depends only on SAM3/PyTorch/PIL/numpy — never on dataset APIs.
- `fsod_eval/`: episodic protocol (support sampling, inference, DINO
  prototypes, COCO scoring, episode-package export). The DINO fusion weight
  lives in the method YAML (`dino.score_alpha`, journal default 0.5), not in
  code constants scattered across runners.
- `coco_eval/`: evaluation only; no model code.
- Episode packages are data, not code: frozen `support.json` / `test_gt.json`
  whose SHA-256 hashes are recorded in `provenance.json`. Changing them
  changes the benchmark — never regenerate them casually.

## Adding a dataset

1. Add images under `datasets/<name>/` (or document the external download in
   `datasets/README.md`).
2. Add `configs/fsod_eval/episodic_<name>_<k>shot.yaml`.
3. Freeze episodes with `fsod-prepare-episode-packages` and commit the
   stripped packages (no `*_work/` outputs, no absolute paths).
