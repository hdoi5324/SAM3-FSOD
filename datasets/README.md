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

Annotations and images are obtained from Squidle (annotation set 20054).
Place the COCO export as:

```
datasets/utas_sponges_20054/
├── annotations/annotations_coco.json
└── images/
```

`configs/fsod_eval/episodic_utas_sponges_20054.yaml` and the episode
packages' `images_dir` (`datasets/utas_sponges_20054/images`) point at these
locations; for single-package runs pass
`--images-dir datasets/utas_sponges_20054/images`.

TODO (Heather): add step-by-step Squidle export/download instructions here
before public release — which set to export, COCO export options, and how
to download the image files.
