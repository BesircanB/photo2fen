"""Check step 2d (tall crops): does every whole piece fit inside its square's crop?

    python -m src.board_squares.check_crops
    python -m src.board_squares.check_crops --photos D:/somewhere/chess-board-mydata

ChessReD val and renders (they have a box per piece), with the TRUE corners, for both crop methods:
    fits = at least 95% of the piece's labelled box lies inside its square's crop
    size = average crop area in square-widths squared (smaller = less of the neighbours in the crop)
Your photos have no piece boxes, so we look instead: crop sheets (all 64 crops of one photo, each
labelled with its square and the piece the true FEN says is there).

Saves in outputs/board_squares/: crops_<photo>_<method>.jpg for one ChessReD photo and two of
yours (one from White's side, one from the side), for both methods.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from src.board_squares.crops import METHODS, crop_frames, tall_crops
from src.board_squares.datasets import OWN_PHOTOS, chessred_val, own_photos, renders_val
from src.board_squares.flatten import flatten_board
from src.board_squares.squares import SQUARES, square_outline
from src.dataset.chessred import ROOT

OUT = ROOT / "outputs" / "board_squares"
FITS = 0.95


def inside_fraction(piece: list[float], frame) -> float:
    """Share of the piece's labelled box [x, y, w, h] that lies inside the (possibly tilted) crop.
    Measured on a 20 x 20 grid of points spread over the box."""
    x, y, w, h = piece
    bottom_left, bottom_right, top_left = frame
    across, up = bottom_right - bottom_left, top_left - bottom_left
    grid = np.stack(np.meshgrid(np.linspace(x, x + w, 20), np.linspace(y, y + h, 20)), -1).reshape(-1, 2)
    # Express every point as bottom_left + a * across + b * up; inside means 0 <= a, b <= 1.
    ab = np.linalg.solve(np.stack([across, up], axis=1), (grid - bottom_left).T).T
    return float(np.mean(np.all((ab >= -1e-9) & (ab <= 1 + 1e-9), axis=1)))


def check(title: str, examples, sheet_from: dict) -> list[str]:
    fractions = {method: {} for method in METHODS}
    sizes = {method: [] for method in METHODS}
    for example in examples:
        board = flatten_board(example.photo, example.corners)
        sheet_from.setdefault(title, (example, board))
        for method in METHODS:
            frames = crop_frames(board, example.photo.shape, method)
            for square, piece_box in example.pieces:
                fractions[method].setdefault(piece_kind(example, square), []).append(inside_fraction(piece_box, frames[square]))
                bottom_left, bottom_right, top_left = frames[square]
                area = np.linalg.norm(bottom_right - bottom_left) * np.linalg.norm(top_left - bottom_left)
                sizes[method].append(area / board_square_width(board, square) ** 2)
    lines = []
    for method in METHODS:
        if not fractions[method]:
            return [f"{title:<10} no photos found"]
        every = np.concatenate([np.array(v) for v in fractions[method].values()])
        parts = [f"{k} {100 * np.mean(np.array(v) >= FITS):.1f}%" for k, v in sorted(fractions[method].items())]
        lines.append(f"{title:<10} {method:<8} {len(every)} pieces | whole piece fits: {100 * np.mean(every >= FITS):.2f}%"
                     f" | size {np.mean(sizes[method]):.1f} | by type: " + ", ".join(parts))
    return lines


def board_square_width(board, square: str) -> float:
    outline = square_outline(board, square)
    return float(outline[:, 0].max() - outline[:, 0].min())


def piece_kind(example, square: str) -> str:
    """K, Q, R, B, N or P for the piece on `square` (colour ignored)."""
    return example.kinds.get(square, "?").upper()


def fen_pieces(fen: str) -> dict[str, str]:
    """Square name -> piece letter, from the board part of a FEN."""
    pieces, rows = {}, fen.split()[0].split("/")
    for row, text in enumerate(rows):
        col = 0
        for char in text:
            if char.isdigit():
                col += int(char)
            else:
                pieces["abcdefgh"[col] + str(8 - row)] = char
                col += 1
    return pieces


def crop_sheet(photo: np.ndarray, board, labels: dict[str, str], title: str, method: str) -> np.ndarray:
    """8 x 8 grid of all 64 crops (a8 top-left, like the flat board), each labelled square + piece."""
    crops = tall_crops(photo, board, method)
    tiles = []
    for name in SQUARES:
        tile = cv2.copyMakeBorder(crops[name], 22, 4, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        text = f"{name} {labels.get(name, '.')}"
        color = (0, 0, 0) if name not in labels else ((0, 0, 200) if labels[name].isupper() else (200, 0, 0))
        cv2.putText(tile, text, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        tiles.append(tile)
    grid = np.vstack([np.hstack(tiles[r * 8:(r + 1) * 8]) for r in range(8)])
    head = np.full((44, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return np.vstack([head, grid])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=OWN_PHOTOS, help="your own photo folder (with corners.json)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    first: dict = {}
    for line in check("ChessReD", chessred_val(), first) + check("Render", renders_val(), first):
        print(line)
    if "ChessReD" in first:
        example, board = first["ChessReD"]
        labels = example.kinds
        for method in METHODS:
            sheet = crop_sheet(example.photo, board, labels, f"ChessReD {example.name}, {method} crops", method)
            cv2.imwrite(str(OUT / f"crops_chessred_{method}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if (args.photos / "labels.csv").exists():
        with open(args.photos / "labels.csv", newline="", encoding="utf-8") as f:
            rows = {row["file"]: row for row in csv.DictReader(f)}
        wanted = {"White near you": "white_side", "Left side: a-file near you": "left_side"}
        for example in own_photos("practice", args.photos):
            tag = wanted.pop(rows[example.name]["side_near_camera"], None)
            if tag:
                board = flatten_board(example.photo, example.corners)
                for method in METHODS:
                    title = f"Your board {example.name} ({rows[example.name]['side_near_camera']}), {method} crops"
                    sheet = crop_sheet(example.photo, board, fen_pieces(rows[example.name]["fen"]), title, method)
                    cv2.imwrite(str(OUT / f"crops_own_{tag}_{method}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Crop sheets in {OUT}")


if __name__ == "__main__":
    main()
