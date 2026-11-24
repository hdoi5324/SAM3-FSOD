# Reproducing the paper results

All headline results use \(\alpha = 0.5\) (DINO score fusion) with one of two
method configs that differ only in the text seed:

| Method in paper | Config | `text_prompt` |
|---|---|---|
| SAM3-FSOD (no text / visual) | `configs/fsod_eval/method_sam3_mean_ex_embed_per_image.yaml` | `visual` |
| SAM3-FSOD (with text) | `configs/fsod_eval/method_sam3_mean_ex_embed_per_image_classname.yaml` | `class_name` |

## Per-dataset episodic evaluation

| Dataset | Episodic configs | Episode packages |
|---|---|---|
| ArTaxOr | `configs/fsod_eval/episodic_artaxor_{1,5,10}shot.yaml` | `episode_packages/cdfsod_artaxor/` |
| Clipart1k | `configs/fsod_eval/episodic_clipart1k_{1,5,10}shot.yaml` | `episode_packages/cdfsod_clipart1k/` |
| DIOR | `configs/fsod_eval/episodic_dior_{1,5,10}shot.yaml` | `episode_packages/cdfsod_dior/` |
| FISH | `configs/fsod_eval/episodic_fish_{1,5,10}shot.yaml` | `episode_packages/cdfsod_fish/` |
| NEU-DET | `configs/fsod_eval/episodic_neu_det_{1,5,10}shot.yaml` | `episode_packages/cdfsod_neu_det/` |
| UODD | `configs/fsod_eval/episodic_uodd_{1,5,10}shot.yaml` | `episode_packages/cdfsod_uodd/` |
| UTAS sponges | `configs/fsod_eval/episodic_utas_sponges_20054.yaml` | `episode_packages/utas_sponges_20054/` (k=1,5,10,15,20,30; seeds 42–46) |

Example:

```bash
uv run --extra cu124 fsod-eval -c configs/fsod_eval/episodic_fish_5shot.yaml
# metrics: outputs/fsod_eval/<run>/.../metrics.json, summary.csv
```

To re-score an existing run at a different \(\alpha\) (no GPU inference):

```bash
uv run --extra cu124 python scripts/ablate_dino_score_alpha.py \
  --predictions <predictions_coco.json> --gt <test_gt.json> \
  --alphas 0,0.25,0.5,0.75,1.0
```

Expected metric values per table: *(fill in from the journal tables before
tagging v1.0.0)*
