"""Check step 2a (flatten) on ChessReD val, the Blender renders and your own practice photos.

    python -m src.board_squares.check_flatten
    python -m src.board_squares.check_flatten --photos D:/somewhere/chess-board-mydata

Three checks, all using the TRUE corners (so we test the flattening, not the corner finder):
  1. Round trip: 200 random points photo -> flat -> photo must come back to the same spot.
  2. Corners: the 4 photo corners must land exactly on the flat board's 4 corners.
  3. Pieces (ChessReD and renders, which have a box per piece): the bottom middle of each piece's
     box should fall on its labelled square. The bottom of a box is the front edge of the piece's
     base, so a few land on the square in front; this is a rough check, step 2e measures it properly.

Saves outputs/board_squares/flatten_examples.jpg: photo + outline next to its flat board with grid.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.board_squares.datasets import OWN_PHOTOS, chessred_val, own_photos, piece_hits, renders_val
from src.board_squares.flatten import BOARD_PX, FLAT_CORNERS, FlatBoard, draw_grid, flatten_board, map_points
from src.dataset.chessred import ROOT

OUT = ROOT / "outputs" / "board_squares"


def round_trip_error(board: FlatBoard, rng: np.random.Generator) -> float:
    """Largest distance (px) after sending 200 random board points photo -> flat -> photo."""
    photo_points = map_points(rng.uniform(0, BOARD_PX, size=(200, 2)), board.flat_to_photo)
    back = map_points(map_points(photo_points, board.photo_to_flat), board.flat_to_photo)
    return float(np.abs(back - photo_points).max())


def corner_error(corners: np.ndarray, board: FlatBoard) -> float:
    """Largest distance (flat px) between the mapped photo corners and the flat board's corners."""
    return float(np.abs(map_points(corners, board.photo_to_flat) - FLAT_CORNERS).max())


def check(title: str, examples, rng, sheet: dict) -> str:
    """Run the 3 checks on one test set and return a summary line."""
    photos, round_trip, corner, total, hits = 0, 0.0, 0.0, 0, 0
    for example in examples:
        board = flatten_board(example.photo, example.corners)
        photos += 1
        round_trip = max(round_trip, round_trip_error(board, rng))
        corner = max(corner, corner_error(example.corners, board))
        if example.pieces is not None:
            total += len(example.pieces)
            hits += piece_hits(board, example.pieces)
        sheet.setdefault(title, (example.photo, example.corners, board))
    text = f"{title:<22} {photos:>4} photos | round trip worst {round_trip:.1e} px | corners worst {corner:.1e} px"
    if total:
        text += f" | piece on its square {hits}/{total} = {100 * hits / total:.1f}%"
    return text


def example_sheet(examples: dict) -> np.ndarray:
    """One row per example: photo with the board outline | flat board with grid (a8 top-left)."""
    rows = []
    for title, (photo, corners, board) in examples.items():
        outlined = photo.copy()
        thick = max(2, int(max(photo.shape[:2]) / 300))
        cv2.polylines(outlined, [corners.astype(np.int32)], True, (0, 255, 255), thick)
        for (x, y), label in zip(corners, ["a8", "h8", "h1", "a1"]):
            cv2.circle(outlined, (int(x), int(y)), 3 * thick, (0, 0, 255), -1)
        h = 600
        left = cv2.resize(outlined, (int(outlined.shape[1] * h / outlined.shape[0]), h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(draw_grid(board.image), (h, h), interpolation=cv2.INTER_AREA)
        for text, pos in (("a8", (6, 30)), ("h1", (h - 44, h - 10)), ("a1", (6, h - 10))):
            cv2.putText(right, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        gap = np.full((h, 20, 3), 255, np.uint8)
        row = np.hstack([left, gap, right])
        header = np.full((50, row.shape[1], 3), 255, np.uint8)
        cv2.putText(header, f"{title}: photo + 4 corners  ->  flattened, 100 px per square", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        rows.append(np.vstack([header, row]))
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)]) for r in rows]
    return np.vstack(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=OWN_PHOTOS, help="your own photo folder (with corners.json)")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    sheet: dict = {}
    print(check("ChessReD", chessred_val(), rng, sheet))
    print(check("Blender render", renders_val(), rng, sheet))
    if (args.photos / "corners.json").exists():
        print(check("Your board", own_photos("practice", args.photos), rng, sheet))
    else:
        print(f"Skipping your photos: no corners.json in {args.photos}")
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "flatten_examples.jpg"), example_sheet(sheet), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Picture: {OUT / 'flatten_examples.jpg'}")


if __name__ == "__main__":
    main()
