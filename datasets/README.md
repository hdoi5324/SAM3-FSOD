# Datasets

Episode packages in `../episode_packages/` contain annotations only — the
images must be obtained separately and placed so the paths below resolve.

## CDFSOD (ArTaxOr, Clipart1k, DIOR, FISH, NEU-DET, UODD)

Download the CDFSOD benchmark from its official release and unpack each
dataset as:

```
datasets/CDFSOD/<DATASET>/          # e.g. datasets/CDFSOD/FISH
├── annotations/{1,5,10}_shot.json, test.json
├── train/
└── test/
```

The episodic configs (`configs/fsod_eval/episodic_*_{1,5,10}shot.yaml`)
already point at these locations. TODO: add exact download URL(s) and licence
notes before public release.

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
