"""SAM3 exemplar segmentation core (public package)."""

from sam3_exemplar.cli_config import load_config_file, set_by_dotted_key, unique_run_dir
from sam3_exemplar.detect import Sam3ExemplarDetector
from sam3_exemplar.exemplar_data import (
    build_exemplar_data_dict,
    parse_exemplar_media_fields,
    row_norm_geometry,
)
from sam3_exemplar.file_exemplars import (
    DEFAULT_IMAGE_CACHE_DIR,
    annotated_image_indices,
    annotation_indices,
    load_coco_exemplar_annotations,
    load_exemplar_annotations,
    select_k_shot_annotations,
)
from sam3_exemplar.geometry import (
    append_exemplar_geometry,
    bbox_of_vertices,
    clip_norm_xy,
    is_axis_aligned_bbox,
    offsets_to_norm_vertices,
    parse_polygon_rel,
    polygon_area_pixels,
)
from sam3_exemplar.images import autocast_scope, load_image, numpy_bgr_to_pil_rgb
from sam3_exemplar.model import (
    SAM3_BPE_PATH,
    Sam3InferenceConfig,
    Sam3ModelConfig,
    configure_torch_for_sam3,
    load_sam3_model,
    make_processor,
    resolve_autocast_dtype,
)
from sam3_exemplar.prompts import (
    build_geometry_prompts,
    build_query_geometry_prompts,
    encode_exemplar_prompts,
    feature_grid_points_in_polygon,
    feature_map_size,
)

__all__ = [
    "DEFAULT_IMAGE_CACHE_DIR",
    "SAM3_BPE_PATH",
    "Sam3ExemplarDetector",
    "Sam3InferenceConfig",
    "Sam3ModelConfig",
    "annotated_image_indices",
    "annotation_indices",
    "append_exemplar_geometry",
    "autocast_scope",
    "bbox_of_vertices",
    "build_exemplar_data_dict",
    "build_geometry_prompts",
    "build_query_geometry_prompts",
    "clip_norm_xy",
    "configure_torch_for_sam3",
    "encode_exemplar_prompts",
    "feature_grid_points_in_polygon",
    "feature_map_size",
    "is_axis_aligned_bbox",
    "load_coco_exemplar_annotations",
    "load_config_file",
    "load_exemplar_annotations",
    "load_image",
    "load_sam3_model",
    "make_processor",
    "numpy_bgr_to_pil_rgb",
    "offsets_to_norm_vertices",
    "parse_exemplar_media_fields",
    "parse_polygon_rel",
    "polygon_area_pixels",
    "resolve_autocast_dtype",
    "row_norm_geometry",
    "select_k_shot_annotations",
    "set_by_dotted_key",
    "unique_run_dir",
]
