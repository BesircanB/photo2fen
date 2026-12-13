"""Step 3c: piece boxes for your own photos, made automatically (the detector learns from boxes).

We know where every piece stands (FEN in labels.csv) and where the board is (clicked corners).
camera.py (step 2d) rebuilds the camera, so we can "stand up" a simple cylinder on each square:
a circle as wide as the piece's base on the board, and the same circle at the piece's height.
The box is the smallest rectangle around both circles as seen in the photo.

Sizes are in squares (1 = one square's width), guessed for a Staunton set and checked by eye
on the picture sheet.

    python -m src.pieces.auto_boxes PHOTO_FOLDER OUT_FOLDER
writes OUT/own_boxes.json ({photo: [[class id, x0, y0, x1, y1], ...]} in full-size pixels),
OUT/labels/<photo>.txt (YOLO format) and OUT/3c_own_boxes_sheet.jpg.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from src.board_squares.camera import board_camera
from src.board_squares.flatten import SQUARE_PX, flatten_board
from src.board_squares.squares import square_cell
from src.pieces.make_crop_sets import CHECK_PHOTOS, NAMES, fen_to_kinds

CLASSES = "PNBRQKpnbrqk"     # detector class id = position here (0 = white pawn, ..., 11 = black king)
SIZE = {                     # (base radius, height) in squares; tuned by eye on Dec 11 sheets
    "p": (0.27, 0.80), "r": (0.29, 0.88), "n": (0.29, 1.00),
    "b": (0.27, 1.12), "q": (0.30, 1.28), "k": (0.30, 1.48),
}
RING = np.linspace(0, 2 * np.pi, 24, endpoint=False)


def piece_box(camera, square: str, letter: str) -> np.ndarray:
    """x0, y0, x1, y1 in photo pixels."""
    radius, height = SIZE[letter.lower()]
    row, col = square_cell(square)
    cx, cy = (col + 0.5) * SQUARE_PX, (row + 0.5) * SQUARE_PX
    r, h = radius * SQUARE_PX, height * SQUARE_PX
    ring = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in RING]
    points = camera.project([(x, y, z) for z in (0.0, h) for x, y in ring])
    return np.concatenate([points.min(axis=0), points.max(axis=0)])


def main(photo_folder: str, out_folder: str):
    folder, out = Path(photo_folder), Path(out_folder)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    clicked = json.loads((folder / "corners.json").read_text())
    with open(folder / "labels.csv", newline="", encoding="utf-8") as f:
        fens = {row["file"]: row["fen"] for row in csv.DictReader(f)}
    practice = json.loads(Path("src/own_board/split.json").read_text())["practice"]
    result, tiles = {}, []
    for name in practice:
        photo = cv2.imread(str(next(folder.glob(f"*/{name}"))))
        h, w = photo.shape[:2]
        corners = np.array(clicked[name], dtype=np.float64)[::-1].copy()    # a8, h8, h1, a1
        board = flatten_board(photo, corners)
        camera = board_camera(board.flat_to_photo, photo.shape)
        boxes = []
        for square, letter in fen_to_kinds(fens[name]).items():
            x0, y0, x1, y1 = np.clip(piece_box(camera, square, letter), 0, [w, h, w, h])
            boxes.append([CLASSES.index(letter), *np.round([x0, y0, x1, y1], 1).tolist()])
        result[name] = boxes
        lines = [f"{c} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
                 for c, x0, y0, x1, y1 in boxes]
        (out / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(lines) + "\n")
        # picture: boxes on the photo, white pieces green, black pieces red
        image = photo.copy()
        thick = max(2, w // 600)
        for c, x0, y0, x1, y1 in boxes:
            color = (0, 200, 0) if c < 6 else (0, 0, 255)
            cv2.rectangle(image, (int(x0), int(y0)), (int(x1), int(y1)), color, thick)
            cv2.putText(image, CLASSES[c], (int(x0), int(y0) - 5), cv2.FONT_HERSHEY_SIMPLEX, w / 1500, color, thick)
        image = cv2.resize(image, (700, int(700 * h / w)))
        tag = "check" if name in CHECK_PHOTOS else "train"
        cv2.putText(image, f"{tag} {name}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
        cv2.putText(image, f"{tag} {name}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
        tiles.append(image)
    (out / "own_boxes.json").write_text(json.dumps(result, indent=1))
    height = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % 4)
    sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(out / "3c_own_boxes_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(result)} photos, {sum(len(b) for b in result.values())} boxes")


if __name__ == "__main__":
    main(*sys.argv[1:3])
