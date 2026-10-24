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

ROOT = Path(__file__).resolve().parents[2]   # src/dataset/ -> project folder
DATA = ROOT / "data" / "chessred"
OUT = ROOT / "outputs" / "annotations"
OUT.mkdir(parents=True, exist_ok=True)

# Labels are in original-photo pixels (3072 px Huawei, 3024 px iPhone/Samsung);
# our images are 1024 px, so each photo is scaled by 1024 / its own width.
IMG_SIZE = 1024

# Piece type -> FEN letter (lowercase; uppercased later for white)
LETTER = {"pawn": "p", "rook": "r", "knight": "n", "bishop": "b", "queen": "q", "king": "k"}

# Corner names in a fixed clockwise order: a8, h8, h1, a1
CORNER_ORDER = ["top_left", "top_right", "bottom_right", "bottom_left"]

# OpenCV colors are (Blue, Green, Red)
YELLOW, RED = (0, 255, 255), (0, 0, 255)
WHITE, BLACK, PINK = (255, 255, 255), (0, 0, 0), (180, 0, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_labels() -> tuple[dict, dict[int, dict], dict[int, str], dict[int, dict], dict[int, list[dict]]]:
    """Read annotations.json and build lookup tables keyed by id.

    Returns:
        dataset:    the whole file as loaded
        images:     photo id -> that photo's row      e.g. 3933 -> {"file_name": ..., "width": 3024, ...}
        names:      category id -> category name      e.g. 7 -> "black-rook"
        corners:    photo id -> its 4 named corners   e.g. 3933 -> {"top_left": [x, y], ...}
        pieces:     photo id -> list of its piece rows
    """
    with open(DATA / "annotations.json") as f:
        dataset = json.load(f)

    images = {image["id"]: image for image in dataset["images"]}
    names = {category["id"]: category["name"] for category in dataset["categories"]}
    corners = {row["image_id"]: row["corners"] for row in dataset["annotations"]["corners"]}

    # Group piece rows by the photo they belong to
    pieces: dict[int, list[dict]] = {}
    for piece in dataset["annotations"]["pieces"]:
        pieces.setdefault(piece["image_id"], []).append(piece)

    return dataset, images, names, corners, pieces


def fen_letter(category_name: str) -> str:
    """Turn a category name into its FEN letter: "black-rook" -> "r", "white-king" -> "K"."""
    color, piece_type = category_name.split("-")   # "black-rook" -> "black", "rook"
    letter = LETTER[piece_type]                      # "rook" -> "r"
    return letter.upper() if color == "white" else letter


def draw(img: np.ndarray, photo_corners: dict | None, photo_pieces: list[dict],
         names: dict[int, str], scale: float) -> np.ndarray:
    """Draw one photo's labels on top of it.

    Args:
        img:            the photo, as a height x width x 3 array of pixels
        photo_corners:  this photo's 4 named corners, or None if it has no corner labels
        photo_pieces:   this photo's piece rows
        names:          category id -> category name
        scale:          multiply label coordinates by this to get our 1024-px coordinates
    """
    # Board outline + the 4 named corners
    if photo_corners:
        points = np.array([photo_corners[name] for name in CORNER_ORDER]) * scale
        cv2.polylines(img, [points.astype(np.int32)], isClosed=True, color=YELLOW, thickness=2)
        for name, (x, y) in zip(CORNER_ORDER, points):
            cv2.circle(img, (int(x), int(y)), radius=7, color=RED, thickness=-1)  # -1 = filled
            cv2.putText(img, name, (int(x) + 8, int(y) - 8), FONT, 0.6, RED, 2)

    # One letter per piece, at the bottom-centre of its box (where it stands on the board)
    for piece in photo_pieces:
        x, y, w, h = np.array(piece["bbox"]) * scale
        letter = fen_letter(names[piece["category_id"]])
        # White pieces: white letter, black outline. Black pieces: pink letter, white outline.
        fill, outline = (WHITE, BLACK) if letter.isupper() else (PINK, WHITE)
        position = (int(x + w / 2) - 9, int(y + h) - 4)
        cv2.putText(img, letter, position, FONT, 0.9, outline, 5)  # thick = outline
        cv2.putText(img, letter, position, FONT, 0.9, fill, 2)     # thin on top = letter
    return img


def print_dataset_stats(dataset: dict, images: dict, names: dict[int, str],
                        corners: dict, pieces: dict[int, list[dict]]) -> None:
    """Print a few numbers about the dataset."""
    counts = Counter(names[piece["category_id"]] for piece in dataset["annotations"]["pieces"])
    pieces_per_photo = [len(rows) for rows in pieces.values()]
    print(f"{len(images)} photos, {len(corners)} with corner labels")
    print(f"pieces per photo: min {min(pieces_per_photo)}, mean {np.mean(pieces_per_photo):.1f}, "
          f"max {max(pieces_per_photo)}")
    print(f"empty squares per photo on average: {64 - np.mean(pieces_per_photo):.1f} of 64")
    print("piece counts:", dict(counts.most_common()))


def draw_sample_photos(dataset: dict, images: dict, names: dict[int, str],
                       corners: dict, pieces: dict[int, list[dict]], count: int = 6) -> None:
    """Draw labels on `count` random ChessReD2K test photos and save them, plus a 2x3 grid."""
    random.seed(0)  # same photos every run
    photo_ids = random.sample(dataset["splits"]["chessred2k"]["test"]["image_ids"], count)

    tiles = []
    for photo_id in photo_ids:
        image = images[photo_id]
        img = cv2.imread(str(DATA / image["path"]))
        img = draw(img, corners.get(photo_id), pieces.get(photo_id, []), names, IMG_SIZE / image["width"])
        caption = f"id {photo_id}  game {image['game_id']}  move {image['move_id']}"
        cv2.putText(img, caption, (10, 30), FONT, 0.9, WHITE, 3)
        cv2.imwrite(str(OUT / f"labels_{photo_id}.jpg"), img)
        tiles.append(cv2.resize(img, (512, 512)))

    # Two rows of three: hstack joins side by side, vstack joins top to bottom
    grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    cv2.imwrite(str(OUT / "labels_grid.jpg"), grid)
    print("saved", OUT / "labels_grid.jpg")


def main() -> None:
    dataset, images, names, corners, pieces = load_labels()
    print_dataset_stats(dataset, images, names, corners, pieces)
    draw_sample_photos(dataset, images, names, corners, pieces)


if __name__ == "__main__":
    main()
