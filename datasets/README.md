# Datasets

Episode packages in `../episode_packages/` contain annotations only — the
images must be obtained separately and placed so the paths below resolve.

## CDFSOD (ArTaxOr, Clipart1k, DIOR, FISH, NEU-DET, UODD)

Download the target datasets from the official CDFSOD benchmark
(Fu et al., *Cross-Domain Few-Shot Object Detection via Enhanced Open-Set
Object Detector*, ECCV 2024):
<https://github.com/lovelyqian/CDFSOD-benchmark> — its README links the
dataset archives (Google Drive / Baidu Pan), including the
`{1,5,10}_shot.json` splits used here (their "DeepFish" is `FISH` here).
Please cite the benchmark and the original dataset papers if you use them.
The benchmark repository is Apache-2.0, but the underlying datasets retain
their own licences/terms — check each source before redistributing.

Unpack each dataset as:

```
datasets/CDFSOD/<DATASET>/          # e.g. datasets/CDFSOD/FISH
├── annotations/{1,5,10}_shot.json, test.json
├── train/
└── test/
```

The episodic configs (`configs/fsod_eval/episodic_*_{1,5,10}shot.yaml`)
already point at these locations.

## UTAS sponges (`utas_sponges_20054`)

The annotations are committed in this repo (exported from Squidle
annotation set 20054). Alternatively, the annotations and images can be
downloaded directly from [Squidle+](https://squidle.org) following the
instructions in the SQUIDLE+ wiki, e.g.
[Downloading media](https://squidle.org/wiki/instructions_and_tutorials/download_media_objects)
(see the [wiki index](https://squidle.org/wiki) for the annotation-export
guides):

```
datasets/utas_sponges_20054/
├── annotations/annotations_coco.json   # committed (790 images, 377 anns)
├── media_collection.csv                # committed (per-image download URLs)
└── images/                             # downloaded (see below, not in git)
```

The images themselves are hosted publicly on the IMOS S3 bucket and are
not in git. The per-image download links are committed in
`media_collection.csv` (Squidle media collection export for this set:
`id` = Squidle media id, `key` = file stem, `path_best` = download URL,
plus pose metadata), so fetching the images is just:

```bash
python scripts/download_utas_images.py
```

The script downloads exactly the 790 images named in
`annotations_coco.json` into `datasets/utas_sponges_20054/images/`, skips
files already present (re-runs resume), and reports any annotated images
still missing at the end. (Other link lists — CSV with a URL column, or one
URL per line — can be passed with `--list`.)

`configs/fsod_eval/episodic_utas_sponges_20054.yaml` and the episode
packages' `images_dir` (`datasets/utas_sponges_20054/images`) point at
these locations; for single-package runs pass
`--images-dir datasets/utas_sponges_20054/images`.
