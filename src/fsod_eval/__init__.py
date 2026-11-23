"""Few-shot object detection episodic evaluation (FsDet-style support/test protocol)."""

from fsod_eval.aggregate import aggregate_episode_metrics
from fsod_eval.sample_support import sample_k_shot_support
from fsod_eval.splits import drop_images_with_maskless_annotations, split_support_pool_and_test

__all__ = [
    "aggregate_episode_metrics",
    "drop_images_with_maskless_annotations",
    "sample_k_shot_support",
    "split_support_pool_and_test",
]
