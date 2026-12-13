"""Step 3a: check the Roboflow "Chess Pieces v1" set and give every photo its board corners.

For each photo: the corner finder (YOLO + classical backup) finds the board, the dark-square rule
and the "White near camera" guess name the squares (step 2), and each piece box's bottom middle
gives the square the piece stands on. A photo is "clean" if the board was found, every box foot
lands on the board, and no two boxes land on the same square.

    python -m src.pieces.check_roboflow ZIP OUT_FOLDER

Writes OUT_FOLDER/roboflow_boards.json (per photo: split, corners a8,h8,h1,a1, method, clean,
square -> FEN letter) and OUT_FOLDER/3a_roboflow_*.jpg picture sheets.
"""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from src.board_finder import CornerFinder
from src.board_squares.orientation import orient_board
from src.board_squares.squares import SQUARES, square_at, square_outline

# Roboflow class ids -> FEN letters. Id 0 "bishop" (no colour) has a single box in the whole set
# (train photo f1ea0167...); looked at by eye on Dec 11: it is a black bishop.
LETTERS = ["b", "b", "k", "n", "p", "q", "r", "B", "K", "N", "P", "Q", "R"]


def read_split(archive: zipfile.ZipFile):
    for name in sorted(n for n in archive.namelist() if "/images/" in n and n.endswith(".jpg")):
        split = name.split("/")[0]
        photo = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
        label = name.replace("/images/", "/labels/")[:-4] + ".txt"
        boxes = []
        for line in archive.read(label).decode().splitlines():
            if line.strip():
                c, x, y, w, h = line.split()[:5]
                boxes.append((int(c), float(x), float(y), float(w), float(h)))
        yield split, Path(name).name, photo, boxes


def check_photo(photo, boxes, found):
    """(oriented board or None, {square: letter}, number of feet off the board, number of doubles)."""
    if found.corners is None:
        return None, {}, len(boxes), 0
    oriented = orient_board(photo, found.corners)
    h, w = photo.shape[:2]
    squares, off, doubles = {}, 0, 0
    for c, x, y, bw, bh in boxes:
        square = square_at(oriented.board, x * w, (y + bh / 2) * h)
        if square is None:
            off += 1
        elif square in squares:
            doubles += 1
        else:
            squares[square] = LETTERS[c] or "?"
    return oriented, squares, off, doubles


def draw(photo, oriented, boxes, title):
    image = photo.copy()
    h, w = image.shape[:2]
    if oriented is not None:
        for name in SQUARES:
            cv2.polylines(image, [square_outline(oriented.board, name).astype(np.int32)], True, (0, 255, 255), 3)
        a1 = square_outline(oriented.board, "a1").mean(axis=0).astype(int)
        cv2.putText(image, "a1", tuple(a1), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 255), 5)
    for c, x, y, bw, bh in boxes:
        x0, y0, x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h), int((x + bw / 2) * w), int((y + bh / 2) * h)
        cv2.rectangle(image, (x0, y0), (x1, y1), (0, 0, 255), 3)
        cv2.circle(image, (int(x * w), y1), 12, (0, 0, 255), -1)
        cv2.putText(image, LETTERS[c] or "?", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
    image = cv2.resize(image, (600, int(600 * h / w)))
    cv2.putText(image, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 4)
    cv2.putText(image, title, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return image


def sheet(images, path, cols=3):
    if not images:
        return
    blank = np.full_like(images[0], 255)
    images = images + [blank] * (-len(images) % cols)
    rows = [np.hstack(images[i:i + cols]) for i in range(0, len(images), cols)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main(zip_path: str, out_folder: str):
    out = Path(out_folder)
    out.mkdir(parents=True, exist_ok=True)
    finder = CornerFinder()
    results, problems, good = {}, [], []
    with zipfile.ZipFile(zip_path) as archive:
        for split, name, photo, boxes in read_split(archive):
            found = finder.find(photo)
            oriented, squares, off, doubles = check_photo(photo, boxes, found)
            clean = oriented is not None and off == 0 and doubles == 0 and "?" not in squares.values()
            results[name] = {
                "split": split, "method": found.method, "clean": clean, "boxes": len(boxes),
                "off_board": off, "doubles": doubles,
                "corners": None if oriented is None else oriented.corners.round(1).tolist(),
                "squares": squares,
            }
            title = f"{split} {found.method} boxes {len(boxes)} off {off} dbl {doubles}"
            if not clean:
                problems.append(draw(photo, oriented, boxes, title))
            elif len(boxes) >= 10 and len(good) < 6:
                good.append(draw(photo, oriented, boxes, title))
    (out / "roboflow_boards.json").write_text(json.dumps(results, indent=1))
    sheet(problems[:24], out / "3a_roboflow_problems.jpg")
    sheet(good, out / "3a_roboflow_good.jpg")
    for split in ("train", "valid", "test"):
        rows = [r for r in results.values() if r["split"] == split]
        print(f"{split:5s} photos {len(rows):3d}  board found {sum(r['method'] is not None for r in rows):3d}"
              f"  (classical {sum(r['method'] == 'classical' for r in rows)})  clean {sum(r['clean'] for r in rows):3d}"
              f"  boxes {sum(r['boxes'] for r in rows)}  off board {sum(r['off_board'] for r in rows)}"
              f"  doubles {sum(r['doubles'] for r in rows)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
