"""Unit tests for polygon_from_bbox support geometry helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch
from PIL import Image

from sam3_exemplar.polygon_from_bbox import (
    apply_polygon_from_bbox_to_lists,
    mask_contains_norm_point,
    mask_fraction_inside_bbox,
    save_polygon_from_bbox_debug,
    select_best_contained_mask_index,
    select_best_mask_for_click,
    select_best_mask_index,
)


def test_select_best_mask_index_argmax_and_empty():
    assert select_best_mask_index(torch.tensor([0.1, 0.9, 0.3])) == 1
    assert select_best_mask_index(torch.tensor([])) is None
    assert select_best_mask_index(None) is None


def test_mask_fraction_and_contained_selection():
    # Image 8x8; GT box covers center square [2,6)x[2,6) -> norm xywh (0.25,0.25,0.5,0.5)
    box = (0.25, 0.25, 0.5, 0.5)
    inside = np.zeros((8, 8), dtype=bool)
    inside[2:6, 2:6] = True
    spill = inside.copy()
    spill[0, 0] = True  # one pixel outside
    assert mask_fraction_inside_bbox(inside, box) == 1.0
    assert mask_fraction_inside_bbox(spill, box) < 1.0

    masks = torch.stack(
        [
            torch.from_numpy(spill)[None],
            torch.from_numpy(inside)[None],
        ],
        dim=0,
    )
    scores = torch.tensor([0.99, 0.5])  # spill has higher score but must be rejected
    assert select_best_contained_mask_index(masks, scores, box) == 1
    assert select_best_contained_mask_index(masks, scores[:1], box) is None


def test_select_best_mask_for_click_prefers_contained_cover():
    box = (0.25, 0.25, 0.5, 0.5)
    inside = np.zeros((8, 8), dtype=bool)
    inside[2:6, 2:6] = True
    spill = np.zeros((8, 8), dtype=bool)
    spill[:, :] = True
    miss = np.zeros((8, 8), dtype=bool)
    miss[0:2, 0:2] = True  # does not cover centre click
    masks = torch.stack(
        [
            torch.from_numpy(spill)[None],
            torch.from_numpy(inside)[None],
            torch.from_numpy(miss)[None],
        ],
        dim=0,
    )
    scores = torch.tensor([0.99, 0.5, 0.9])
    assert mask_contains_norm_point(inside, 0.5, 0.5)
    assert not mask_contains_norm_point(miss, 0.5, 0.5)
    # spill covers click but is not contained; inside is contained
    assert select_best_mask_for_click(masks, scores, 0.5, 0.5, box, min_frac_inside=0.95) == 1
    # without a box filter, highest-score click cover wins (spill)
    assert select_best_mask_for_click(masks, scores, 0.5, 0.5, None) == 0


def test_apply_polygon_from_bbox_picks_contained_mask_and_falls_back(tmp_path):
    # Contained high-quality mask vs spilling high-score mask
    good = torch.zeros((1, 8, 8), dtype=torch.bool)
    good[0, 2:6, 2:6] = True
    spill = torch.zeros((1, 8, 8), dtype=torch.bool)
    spill[0, 0:7, 0:7] = True  # extends outside the GT box

    processor = MagicMock()
    processor.reset_all_prompts = MagicMock()

    def _ground(state, boxes, box_labels, points, point_labels, mask_threshold=0.5):
        if not hasattr(_ground, "n"):
            _ground.n = 0
        _ground.n += 1
        if _ground.n == 1:
            state["masks"] = torch.stack([spill, good], dim=0)
            state["scores"] = torch.tensor([0.99, 0.8])
        else:
            state["masks"] = torch.zeros((0, 1, 8, 8), dtype=torch.bool)
            state["scores"] = torch.tensor([])
        return state

    processor.forward_grounding_with_geometry_prompts = _ground
    state = {"backbone_out": None}
    img = Image.new("RGB", (8, 8), color=(40, 40, 40))

    # Box covering the good square only
    boxes = [(0.25, 0.25, 0.5, 0.5), (0.2, 0.2, 0.3, 0.3)]
    polygons = [None, None]
    new_boxes, new_polys, n_fb = apply_polygon_from_bbox_to_lists(
        processor,
        state,
        boxes,
        polygons,
        debug_image=img,
        debug_dir=tmp_path,
        debug_stem="t",
    )

    assert new_boxes[0] is None
    assert new_polys[0] is not None
    assert len(new_polys[0]) >= 3
    assert new_boxes[1] == boxes[1]
    assert new_polys[1] is None
    assert n_fb == 1
    assert (tmp_path / "t_box0.jpg").is_file()
    assert (tmp_path / "t_box1.jpg").is_file()


def test_apply_polygon_from_bbox_preserves_none_box_slots():
    processor = MagicMock()
    processor.reset_all_prompts = MagicMock()
    processor.forward_grounding_with_geometry_prompts = MagicMock(
        side_effect=AssertionError("should not ground None boxes")
    )
    state = {}
    new_boxes, new_polys, n_fb = apply_polygon_from_bbox_to_lists(
        processor,
        state,
        [None],
        [[(0.1, 0.1), (0.5, 0.1), (0.5, 0.5)]],
    )
    assert new_boxes == [None]
    assert new_polys[0] is not None
    assert n_fb == 0
    processor.forward_grounding_with_geometry_prompts.assert_not_called()


def test_save_polygon_from_bbox_debug_writes(tmp_path: Path):
    img = Image.new("RGB", (32, 32), color=(10, 20, 30))
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:20, 8:20] = True
    out = tmp_path / "dbg.jpg"
    save_polygon_from_bbox_debug(
        img, (0.25, 0.25, 0.4, 0.4), mask, out, score=0.7, status="ok"
    )
    assert out.is_file()
