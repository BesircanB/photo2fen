"""Visualize ChessReD annotations to check that we read the labels correctly.

Draws the labels on top of a few photos:
  - the board outline and its 4 named corners (only ChessReD2K has these)
  - a letter on every piece (K Q R B N P, uppercase = white, lowercase = black)
If the letters sit on the right pieces, our understanding of the labels is right.
"""
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "chessred"
OUT = ROOT / "outputs" / "annotations"
OUT.mkdir(parents=True, exist_ok=True)

# Labels are in original-photo pixels (3072 px Huawei, 3024 px iPhone/Samsung);
# our images are 1024 px, so each photo is scaled by 1024 / its own width.
IMG_SIZE = 1024

# Piece name -> FEN letter (uppercase white, lowercase black)
LETTER = {"pawn": "p", "rook": "r", "knight": "n", "bishop": "b", "queen": "q", "king": "k"}


def load_labels():
    with open(DATA / "annotations.json") as f:
        d = json.load(f)
    images = {im["id"]: im for im in d["images"]}
    names = {c["id"]: c["name"] for c in d["categories"]}
    corners = {c["image_id"]: c["corners"] for c in d["annotations"]["corners"]}
    pieces = {}
    for p in d["annotations"]["pieces"]:
        pieces.setdefault(p["image_id"], []).append(p)
    return d, images, names, corners, pieces


def fen_letter(name):
    color, kind = name.split("-")
    letter = LETTER[kind]
    return letter.upper() if color == "white" else letter


def draw(img, corners, pieces, names, scale):
    # Board outline + named corners
    if corners:
        order = ["top_left", "top_right", "bottom_right", "bottom_left"]
        pts = np.array([corners[k] for k in order]) * scale
        cv2.polylines(img, [pts.astype(np.int32)], True, (0, 255, 255), 2)
        for k, (x, y) in zip(order, pts):
            cv2.circle(img, (int(x), int(y)), 7, (0, 0, 255), -1)
            cv2.putText(img, k, (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # One letter per piece, at the bottom-centre of its box (where it stands on the board)
    for p in pieces:
        x, y, w, h = (np.array(p["bbox"]) * scale)
        letter = fen_letter(names[p["category_id"]])
        # White pieces: white letter, black outline. Black pieces: pink letter, white outline.
        # (Colors are BGR in OpenCV.)
        if letter.isupper():
            fill, outline = (255, 255, 255), (0, 0, 0)
        else:
            fill, outline = (180, 0, 255), (255, 255, 255)
        pos = (int(x + w / 2) - 9, int(y + h) - 4)
        cv2.putText(img, letter, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9, outline, 5)
        cv2.putText(img, letter, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9, fill, 2)
    return img


def main():
    d, images, names, corners, pieces = load_labels()

    # --- A few numbers about the dataset ---
    counts = Counter(names[p["category_id"]] for p in d["annotations"]["pieces"])
    per_image = [len(v) for v in pieces.values()]
    print(f"{len(images)} photos, {len(corners)} with corner labels")
    print(f"pieces per photo: min {min(per_image)}, mean {np.mean(per_image):.1f}, max {max(per_image)}")
    print(f"empty squares per photo on average: {64 - np.mean(per_image):.1f} of 64")
    print("piece counts:", dict(counts.most_common()))

    # --- Draw labels on 6 random photos from the ChessReD2K test split ---
    random.seed(0)
    ids = random.sample(d["splits"]["chessred2k"]["test"]["image_ids"], 6)
    tiles = []
    for i in ids:
        im = images[i]
        img = cv2.imread(str(DATA / im["path"]))
        img = draw(img, corners.get(i), pieces.get(i, []), names, IMG_SIZE / im["width"])
        cv2.putText(img, f"id {i}  game {im['game_id']}  move {im['move_id']}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
        cv2.imwrite(str(OUT / f"labels_{i}.jpg"), img)
        tiles.append(cv2.resize(img, (512, 512)))

    grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    cv2.imwrite(str(OUT / "labels_grid.jpg"), grid)
    print("saved", OUT / "labels_grid.jpg")


if __name__ == "__main__":
    main()
