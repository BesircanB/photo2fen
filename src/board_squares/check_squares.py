"""Check step 2c (square names) on all three test sets, and draw the names on one of your side photos.

    python -m src.board_squares.check_squares
    python -m src.board_squares.check_squares --photos D:/somewhere/chess-board-mydata

For each photo: corners sorted like src/board_finder.py -> orient_board (2b) -> square names.
Pieces with a labelled box (ChessReD, renders) are put on a square by the bottom middle of their box:
    after the guess      names as the app shows them before any tap
    after flip if needed what you see after tapping flip on the wrong ones (should match step 2a)

Saves outputs/board_squares/square_names_side_photo.jpg: a photo of yours taken from the side, with
every square's name written on it, as guessed (left) and after one flip (right).
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from src.board_squares.datasets import OWN_PHOTOS, chessred_val, order_clockwise, own_photos, piece_hits, renders_val
from src.board_squares.flatten import flatten_board
from src.board_squares.orientation import flip, orient_board
from src.board_squares.squares import SQUARES, square_center, square_outline
from src.dataset.chessred import ROOT

OUT = ROOT / "outputs" / "board_squares"


def pieces_on_named_square(board, pieces) -> int:
    return piece_hits(board, pieces)


def check(title: str, examples) -> str:
    photos = total = after_guess = after_flip = 0
    for example in examples:
        oriented = orient_board(example.photo, order_clockwise(example.corners))
        photos += 1
        guessed = oriented.board
        right = float(np.linalg.norm(oriented.corners[3] - example.corners[3])) < 1e-3
        fixed = guessed if right else flatten_board(example.photo, flip(oriented.corners))
        total += len(example.pieces)
        after_guess += pieces_on_named_square(guessed, example.pieces)
        after_flip += pieces_on_named_square(fixed, example.pieces)
    if total == 0:
        return f"{title:<16} no photos found"
    return (f"{title:<16} {photos:>4} photos | pieces on their named square: after the guess "
            f"{100 * after_guess / total:.1f}%, after flip if needed {after_flip}/{total} = {100 * after_flip / total:.1f}%")


def draw_names(photo: np.ndarray, board) -> np.ndarray:
    """The photo with every square's name at its centre; a1 outlined in red, h8 in blue."""
    out = photo.copy()
    scale = max(photo.shape[:2]) / 1500
    for name in SQUARES:
        x, y = square_center(board, name)
        size, _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(2 * scale)))
        org = (int(x - size[0] / 2), int(y + size[1] / 2))
        cv2.putText(out, name, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(2, int(6 * scale)))
        cv2.putText(out, name, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(1, int(2 * scale)))
    for name, color in (("a1", (0, 0, 255)), ("h8", (255, 0, 0))):
        cv2.polylines(out, [square_outline(board, name).astype(np.int32)], True, color, max(3, int(6 * scale)))
    return out


def side_photo_picture(folder: Path) -> np.ndarray | None:
    """Left: names as guessed. Right: after one flip. Uses the first practice photo taken from the side."""
    with open(folder / "labels.csv", newline="", encoding="utf-8") as f:
        sides = {row["file"]: row["side_near_camera"] for row in csv.DictReader(f)}
    for example in own_photos("practice", folder):
        if sides.get(example.name, "").startswith(("Left side", "Right side")):
            oriented = orient_board(example.photo, order_clockwise(example.corners))
            flipped = flatten_board(example.photo, flip(oriented.corners))
            panels = []
            for title, board in (("App's guess", oriented.board), ("After tapping flip", flipped)):
                img = draw_names(example.photo, board)
                img = cv2.resize(img, (int(img.shape[1] * 700 / img.shape[0]), 700), interpolation=cv2.INTER_AREA)
                head = np.full((50, img.shape[1], 3), 255, np.uint8)
                cv2.putText(head, f"{title} ({sides[example.name]})", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
                panels.append(np.vstack([head, img]))
            return np.hstack([panels[0], np.full((750, 20, 3), 255, np.uint8), panels[1]])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=OWN_PHOTOS, help="your own photo folder (with corners.json)")
    args = parser.parse_args()
    print(check("ChessReD", chessred_val()))
    print(check("Render", renders_val()))
    if (args.photos / "labels.csv").exists():
        picture = side_photo_picture(args.photos)
        if picture is not None:
            OUT.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / "square_names_side_photo.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(f"Picture: {OUT / 'square_names_side_photo.jpg'}")
    else:
        print(f"Skipping your photos: no labels.csv in {args.photos}")


if __name__ == "__main__":
    main()
