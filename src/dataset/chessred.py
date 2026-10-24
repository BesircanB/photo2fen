"""Load ChessReD photos and labels in our 1024 x 1024 pixel coordinates.

Shared by every script, so all of them read the dataset the same way.
"""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # src/dataset/ -> project folder
DATA = ROOT / "data" / "chessred"
IMG_SIZE = 1024   # our copies of the photos are 1024 x 1024

# Fixed clockwise order of the 4 corners: a8, h8, h1, a1
CORNER_ORDER = ["top_left", "top_right", "bottom_right", "bottom_left"]


@lru_cache(maxsize=1)
def load_annotations() -> dict:
    """The whole annotations.json, loaded once and reused."""
    with open(DATA / "annotations.json") as f:
        return json.load(f)


def photo_ids(split: str, subset: str = "chessred2k") -> list[int]:
    """Photo ids of a split. subset="chessred2k" for photos with corners, "" for the full dataset."""
    splits = load_annotations()["splits"]
    return (splits[subset][split] if subset else splits[split])["image_ids"]


def image_rows() -> dict[int, dict]:
    """photo id -> its row from the images sheet."""
    return {image["id"]: image for image in load_annotations()["images"]}


def true_corners(split: str) -> dict[int, np.ndarray]:
    """photo id -> its 4 true corners as a 4 x 2 array (x, y) in 1024-px coordinates, order a8, h8, h1, a1."""
    images = image_rows()
    corners = {row["image_id"]: row["corners"] for row in load_annotations()["annotations"]["corners"]}
    result = {}
    for photo_id in photo_ids(split):
        scale = IMG_SIZE / images[photo_id]["width"]   # 1024 / 3072 or 1024 / 3024
        result[photo_id] = np.array([corners[photo_id][name] for name in CORNER_ORDER]) * scale
    return result


def read_photo(photo_id: int) -> np.ndarray:
    """The photo's pixels (1024 x 1024 x 3, BGR)."""
    return cv2.imread(str(DATA / image_rows()[photo_id]["path"]))
