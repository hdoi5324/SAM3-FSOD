# SAM3-FSOD

<p align="center">
    <img src="figs/graphical_abstract.png" width="100%" alt="Graphical abstract: SAM3 few-shot detections from exemplar examples are reviewed in the two-stage Detection Review Tool to produce annotated images"></a> <br>
    Graphical abstract from the accompanying paper: exemplar examples prompt
    the SAM3 few-shot detector, and its predicted detections are verified in
    the two-stage <a href="https://github.com/hdoi5324/detection-review-tool">Detection Review Tool</a>
    to produce the final annotated images.
</p>

Few-shot object detection (FSOD) with [SAM3](https://github.com/facebookresearch/sam3)
exemplar prompts and DINOv2 prototype score refinement.

Given a handful of annotated support examples (a *K-shot episode*), SAM3-FSOD
aims to detect every instance of the same class(es) in a set of query/test images —
no training or fine-tuning required.

> **Status:** public code release accompanying our journal paper.
> This repository is exported from a private development repository; see
> [ARCHITECTURE.md](ARCHITECTURE.md) for how the two are kept in sync.

## The method

<p align="center">
    <img src="figs/SAM3-FSOD.png" width="100%" alt="SAM3-FSOD method overview"></a> <br>
    Exemplar images are encoded and aggregated into class prompt tokens;
    target images are detected with the SAM3 fusion encoder/decoder, then
    DINOv2 score refinement and NMS produce the final detections.
</p>

For each episode:

1. **Encode exemplars with SAM3.** The support annotations (bounding boxes
   and/or polygons from a COCO support file) are encoded into SAM3 prompt
   embeddings, pooled as the mean embedding per exemplar image
   (`combine_prompts: mean_ex_embed_per_image`), optionally seeded with text
   (`text_prompt: "visual"` or `"class_name"`).
2. **Detect on query images.** SAM3 proposes instance masks/boxes scored by
   its classification head (`sam3_score`).
3. **Refine scores with DINOv2 prototypes.** A DINOv2 (`dinov2_vitl14`)
   prototype per class is built by pooling DINO features inside the support
   masks/boxes. Each detection is rescored by cosine similarity between its
   pooled DINO features and the class prototypes, and fused:

   \[
   \text{score} = \alpha \cdot \text{sam3\_score} + (1-\alpha) \cdot \text{dino\_cosine}
   \]

   The journal results use **\(\alpha = 0.5\)** (the default in
   `configs/fsod_eval/method_sam3_*.yaml`). Every prediction also carries the
   individual `sam3_score` / `dino_cosine` fields, so any \(\alpha\) can be
   recovered afterwards without re-running inference
   (`scripts/ablate_dino_score_alpha.py`).

## Install

Requires Linux, Python 3.10–3.12, and a CUDA GPU. Install with
[uv](https://docs.astral.sh/uv/), choosing the PyTorch CUDA build for your
driver:

```bash
uv sync --extra cu124   # CUDA 12.4 (Ampere/Ada)
# or
uv sync --extra cu128   # CUDA 12.8 (Blackwell/newer)
```

Always pass exactly one CUDA extra. Verify:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Download the SAM3 checkpoint (from the
[SAM3 release](https://github.com/facebookresearch/sam3); access may require
accepting the SAM3 licence on Hugging Face) and place it at `models/sam3.pt`
(or point `sam3.checkpoint_path` in the method YAML elsewhere). DINOv2 weights
are downloaded automatically via `torch.hub` on first use.

## Quickstart — run one pre-built episode

Episode packages (frozen support/test splits, see `episode_packages/`) let you
reproduce benchmark episodes exactly. With the dataset images in place (see
`datasets/README.md`):

```bash
# CDFSOD FISH, 5-shot, journal method (alpha=0.5)
uv run --extra cu124 python scripts/run_sam3_episode_package.py \
  --package-dir episode_packages/cdfsod_fish/k5_seed0 \
  --images-dir datasets/CDFSOD/FISH \
  --method-config configs/fsod_eval/method_sam3_mean_ex_embed_per_image.yaml \
  --devices 0
```

Results (`predictions_coco.json`, `metrics.json`, `coco_eval_stats_.txt`) are
written to `<package-dir>/sam3_work/`.

## Run the full episodic benchmark

```bash
uv run --extra cu124 fsod-eval -c configs/fsod_eval/episodic_fish_5shot.yaml
```

See `configs/fsod_eval/episodic_*.yaml` for each dataset (CDFSOD: ArTaxOr,
Clipart1k, DIOR, FISH, NEU-DET, UODD; plus UTAS sponges), and
[REPRODUCING.md](REPRODUCING.md) for the exact config/package/command behind
each result in the paper.

### Sweep \(\alpha\) without re-running inference

```bash
uv run --extra cu124 python scripts/ablate_dino_score_alpha.py \
  --predictions <run-dir>/predictions_coco.json \
  --gt episode_packages/cdfsod_fish/k5_seed0/test_gt.json \
  --alphas 0,0.25,0.5,0.75,1.0
```

## Run on your own dataset

You need one COCO-format JSON with `images`, `annotations` (bbox, and
`segmentation` if you want mask AP) and `categories`, plus the image files.
Either split it automatically (random support-pool/test split) or provide
fixed `support_pool` / `test_gt` files — copy
`configs/fsod_eval/episodic_example.yaml` and adjust `dataset.*`, then run
`fsod-eval` as above. To freeze the resulting episodes for repeated runs,
use `fsod-export-episode-packages` / `fsod-prepare-episode-packages`
(`--help` for details).

## Repository layout

| Path | Contents |
|---|---|
| `src/sam3_exemplar/` | SAM3 exemplar encoding + detection core |
| `src/fsod_eval/` | Episodic FSOD evaluation, DINO prototypes, episode packages |
| `src/coco_eval/` | COCO AP evaluation helpers |
| `src/sam3_override/` | Local SAM3 model/processor overrides |
| `configs/fsod_eval/` | Method YAMLs (journal method) + per-dataset episodic YAMLs |
| `episode_packages/` | Frozen K-shot support/test packages (annotations only) |
| `scripts/` | Single-package runner + offline \(\alpha\) sweep |
| `tests/` | Unit tests (CPU) |

## Citation

A paper describing this method is in preparation (an arXiv preprint will be
linked here on submission). Until then, please cite this repository — see
[`CITATION.cff`](CITATION.cff) (synced from the canonical repository) for the
machine-readable citation:

```bibtex
@software{doig2026sam3fsod,
  title  = {Reducing annotation effort of indicator morphospecies with SAM3-based training-free few-shot detection},
  author = {Doig, Heather and Perkins, Nicholas and Williams, Stefan},
  url    = {https://github.com/hdoi5324/SAM3-FSOD},
  year   = {2026}
}
```

## Licence

Licensed under the Apache License, Version 2.0 (see `LICENSE`). SAM3 and
DINOv2 are distributed under their own licences by Meta AI; dataset licences
are described in `datasets/README.md`.

## Acknowledgements

**Sponges.** The imagery and associated annotations used in this study were
accessed through the Squidle+ platform, supported by the Understanding of
Marine Imagery (UMI) Sub-Facility. Data were sourced from Australia’s
Integrated Marine Observing System (IMOS) – IMOS is enabled by the National
Collaborative Research Infrastructure Strategy (NCRIS).
