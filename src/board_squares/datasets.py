"""The three test sets for step 2, all served the same way.

Each yields Example(name, photo, corners, pieces):
    corners  4 x 2 TRUE corners in the photo's pixels, in the order a8, h8, h1, a1 (clockwise on screen)
    pieces   [(square name, [x, y, w, h] box in photo pixels)], or None if the set has no piece boxes
    kinds    square name -> FEN letter of the piece on it (empty if the set has no piece labels here)
"""
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from src.board_squares.flatten import flatten_board
from src.board_squares.squares import square_at
from src.dataset.chessred import ROOT, image_rows, load_annotations, photo_ids, read_photo, true_corners

RENDERS_ZIP = ROOT / "data" / "chesscog_renders" / "val.zip"
OWN_PHOTOS = Path(r"C:\Users\besircan\Desktop\chess-board-mydata")
OWN_SPLIT = ROOT / "src" / "own_board" / "split.json"
CHESSRED_LETTERS = "PRNBQKprnbqk"     # ChessReD category ids 0-11


@dataclass
class Example:
    name: str
    photo: np.ndarray
    corners: np.ndarray
    pieces: list[tuple[str, list[float]]] | None
    kinds: dict[str, str] = field(default_factory=dict)   # square -> FEN letter (K white king, q black queen, ...)


def piece_hits(board, pieces: list[tuple[str, list[float]]]) -> int:
    """How many pieces have their box's bottom middle on their labelled square (board drawn a8 top-left)."""
    return sum(square_at(board, x + w / 2, y + h) == square for square, (x, y, w, h) in pieces)


def order_clockwise(points: np.ndarray) -> np.ndarray:
    """Sort 4 points by angle around their centre, exactly like src/board_finder.py: clockwise on screen."""
    center = points.mean(axis=0)
    return points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]


def chessred_val() -> Iterator[Example]:
    rows, corners_by_id = image_rows(), true_corners("val")   # already a8, h8, h1, a1
    pieces_by_id: dict[int, list] = {}
    for p in load_annotations()["annotations"]["pieces"]:
        pieces_by_id.setdefault(p["image_id"], []).append(p)
    for photo_id in photo_ids("val"):
        photo = read_photo(photo_id)
        if photo is None:              # photo file not on this computer
            continue
        scale = 1024 / rows[photo_id]["width"]
        pieces = [(p["chessboard_position"], [v * scale for v in p["bbox"]]) for p in pieces_by_id.get(photo_id, [])]
        kinds = {p["chessboard_position"]: CHESSRED_LETTERS[p["category_id"]] for p in pieces_by_id.get(photo_id, [])}
        yield Example(rows[photo_id]["file_name"], photo, corners_by_id[photo_id], pieces, kinds)


def renders_val() -> Iterator[Example]:
    """Render corners come in no fixed order. We sort them clockwise and, using the piece labels,
    pick which corner is a8 (the turn that puts the most pieces on their squares)."""
    with zipfile.ZipFile(RENDERS_ZIP) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".json")):
            label = json.loads(archive.read(name))
            photo = cv2.imdecode(np.frombuffer(archive.read(name[:-5] + ".png"), np.uint8), cv2.IMREAD_COLOR)
            pieces = [(p["square"], p["box"]) for p in label["pieces"]]
            clockwise = order_clockwise(np.array(label["corners"], dtype=np.float64))
            options = [np.roll(clockwise, -k, axis=0) for k in range(4)]
            best = int(np.argmax([piece_hits(flatten_board(photo, c), pieces) for c in options]))
            kinds = {p["square"]: p["piece"] for p in label["pieces"]}
            yield Example(Path(name).stem + ".png", photo, options[best], pieces, kinds)


def own_photos(split: str = "practice", folder: Path = OWN_PHOTOS) -> Iterator[Example]:
    """Your photos. corners.json is in click order a1, h1, h8, a8 (counter-clockwise), so it is reversed."""
    clicked = json.loads((folder / "corners.json").read_text())
    for name in json.loads(OWN_SPLIT.read_text())[split]:
        photo = cv2.imread(str(next(folder.glob(f"*/{name}"))))   # upright from the EXIF tag, like the clicks
        yield Example(name, photo, np.array(clicked[name], dtype=np.float64)[::-1].copy(), None)
