"""COCO JSON read/write helpers."""

from __future__ import annotations

import json
import os
import pathlib
import tempfile
from typing import Any, Dict


def write_coco_json(coco_dict: Dict[str, Any], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(coco_dict, fp, indent=2)


def load_coco_json(path: pathlib.Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def write_temp_coco_json(coco_dict: Dict[str, Any], *, prefix: str) -> pathlib.Path:
    fd, tmp_name = tempfile.mkstemp(suffix=".json", prefix=prefix)
    with os.fdopen(fd, "w", encoding="utf-8") as fp:
        json.dump(coco_dict, fp)
    return pathlib.Path(tmp_name)
