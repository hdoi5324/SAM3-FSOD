# Episode packages

Frozen K-shot FSOD episodes: the exact support and test annotations used for
the paper results, so any method can be evaluated on identical episodes.

Each package (`<dataset>/k<K>_seed<S>/`) contains:

| File | Role |
|---|---|
| `support.json` | K-shot support annotations (COCO format) for this episode |
| `support_with_segm.json` | Support with segmentation where available |
| `test_gt.json` | Fixed test ground truth (identical across seeds for a dataset) |
| `selected_ann_ids.json` | Annotation IDs chosen for the support set |
| `split_manifest.json` | How the support pool / test split was built |
| `provenance.json` | Seeds, category names, SHA-256 hashes of support/test |
| `episodic_config.yaml` | Config that produced the package |

Images are not included; see `../datasets/README.md`. Method outputs
(`*_work/` directories) are never committed here.

*(Packages are added by the Phase-4 export; this README ships with the
skeleton so the format is documented first.)*
