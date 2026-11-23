"""Tests for shared exemplar media dict layout."""

from sam3_exemplar.exemplar_data import (
    IDX_BBOXES,
    IDX_POINTS,
    IDX_POLYGONS,
    append_positive_geometry_to_entry,
    build_exemplar_data_dict,
    empty_exemplar_media_lists,
    get_or_create_media_entry,
    parse_exemplar_media_fields,
    row_norm_geometry,
)
from sam3_exemplar.prompts import build_exemplar_data_dict as prompts_build_exemplar_data_dict


def test_empty_exemplar_media_lists_shape():
    entry = empty_exemplar_media_lists()
    assert len(entry) == 6
    assert all(isinstance(slot, list) for slot in entry)


def test_row_norm_geometry_offsets():
    x, y, vertices = row_norm_geometry(0.5, 0.5, "[[0.0, 0.0], [0.1, 0.0], [0.1, 0.1]]")
    assert x == 0.5
    assert y == 0.5
    assert vertices[0] == (0.5, 0.5)


def test_append_positive_geometry_to_entry_matches_six_list_layout():
    entry = empty_exemplar_media_lists()
    append_positive_geometry_to_entry(
        entry,
        0.4,
        0.6,
        [(0.4, 0.6), (0.5, 0.6), (0.5, 0.7)],
    )
    assert len(entry[IDX_BBOXES]) == 1
    assert entry[IDX_POINTS] == [[0.4, 0.6]]
    assert len(entry[IDX_POLYGONS]) == 1


def test_build_exemplar_data_dict_matches_online_layout():
    images = ["https://example.com/a.jpg", "/tmp/b.jpg"]
    bboxes = [[(0.1, 0.2, 0.3, 0.4)], []]
    points = [[(0.5, 0.5)], [(0.6, 0.6)]]
    polygons = [[None], [None]]

    offline = build_exemplar_data_dict(images, bboxes, points, polygons)
    online = prompts_build_exemplar_data_dict(images, bboxes, points, polygons)

    assert offline.keys() == online.keys()
    for key in images:
        assert len(offline[key]) == 6
        assert offline[key] == online[key]


def test_get_or_create_media_entry_reuses_same_lists():
    store: dict = {}
    first = get_or_create_media_entry(store, "img-a")
    second = get_or_create_media_entry(store, "img-a")
    assert first is second


def test_parse_exemplar_media_fields_round_trip():
    entry = empty_exemplar_media_lists()
    entry[IDX_BBOXES].append((0.0, 0.0, 0.1, 0.1))
    entry[IDX_POINTS].append([0.05, 0.05])
    entry[IDX_POLYGONS].append(None)

    boxes, points, neg_boxes, neg_points, polygons, neg_polygons = parse_exemplar_media_fields(entry)
    assert len(boxes) == 1
    assert points == [[0.05, 0.05]]
    assert neg_boxes == []
