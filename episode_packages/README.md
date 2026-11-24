# Episode packages

Frozen K-shot FSOD episodes: the exact support and test annotations used for
the paper results, so any method can be evaluated on identical episodes.

| Dataset | Episodes |
|---|---|
| `cdfsod_artaxor`, `cdfsod_clipart1k`, `cdfsod_dior`, `cdfsod_fish`, `cdfsod_neu_det`, `cdfsod_uodd` | k = 1, 5, 10; seed 0 |
| `utas_sponges_20054` | k = 1, 5, 10, 15, 20, 30; seeds 42–46 |

Each package (`<dataset>/k<K>_seed<S>/`) contains:

| File | Role |
|---|---|
| `support.json` | K-shot support annotations (COCO format) for this episode |
| `support_with_segm.json` | Support with segmentation where available |
| `test_gt.json` | Fixed test ground truth (identical across seeds for a dataset) |
| `selected_ann_ids.json` | Annotation IDs chosen for the support set |
| `split_manifest.json` | How the support pool / test split was built |
| `provenance.json` | Seeds, category names, SHA-256 hashes of support/test |
| `episodic_config.yaml` | Config that produced the package (see UTAS note below) |

Dataset-level files: `episodic_config.yaml`, `split/` (support pool + test
GT + split manifest), and `index.json` / `split_digest.json`, which are
**regenerated at export time** from the shipped files (the working copies
were stale snapshots). All SHA-256 hashes in `provenance.json`,
`index.json` and `split_digest.json` are computed from the frozen files as
shipped, so they verify byte-for-byte.

Images are not included; see `../datasets/README.md`. Method outputs
(`*_work/` directories) are never committed here.

Packages are produced from the canonical repo with
`scripts/strip_episode_packages.py` (see `../ARCHITECTURE.md`); do not edit
them here by hand.

## UTAS notes

* The `k3_*` episodes are **not shipped**: they were prepared from an
  earlier ground-truth revision (278 test annotations vs 268 in the current
  split) and were never evaluated. All other UTAS episodes share the
  current `test_gt.json`.
* The packaged UTAS `episodic_config.yaml` files were adapted at export:
  the method was set to the journal configs
  (`configs/fsod_eval/method_sam3_mean_ex_embed_per_image*.yaml`) and paths
  to the public dataset layout (`datasets/utas_sponges_20054/...`). For a
  full episodic run use `configs/fsod_eval/episodic_utas_sponges_20054.yaml`.
