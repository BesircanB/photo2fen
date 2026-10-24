"""Show the first photo of every ChessReD game in one 10 x 10 grid.

Used to check by eye whether all 100 games use the same board, pieces and room.
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]   # src/dataset/ -> project folder
DATA = ROOT / "data" / "chessred"
OUT = ROOT / "outputs" / "games"
OUT.mkdir(parents=True, exist_ok=True)

TILE = 200          # each thumbnail is TILE x TILE pixels
COLUMNS = 10
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def first_photo_of_each_game(images: list[dict]) -> dict[int, dict]:
    """game id -> the image row with the smallest move_id in that game."""
    first: dict[int, dict] = {}
    for image in images:
        game = image["game_id"]
        if game not in first or image["move_id"] < first[game]["move_id"]:
            first[game] = image
    return first


def main() -> None:
    with open(DATA / "annotations.json") as f:
        dataset = json.load(f)
    first = first_photo_of_each_game(dataset["images"])

    tiles = []
    for game in sorted(first):
        image = first[game]
        img = cv2.resize(cv2.imread(str(DATA / image["path"])), (TILE, TILE))
        caption = f"game {game} {image['camera'].split()[0]}"   # e.g. "game 33 Apple"
        cv2.putText(img, caption, (6, 22), FONT, 0.55, BLACK, 4)
        cv2.putText(img, caption, (6, 22), FONT, 0.55, WHITE, 1)
        tiles.append(img)

    rows = [np.hstack(tiles[i:i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)]
    grid = np.vstack(rows)
    cv2.imwrite(str(OUT / "all_games.jpg"), grid)
    print(f"{len(tiles)} games, saved {OUT / 'all_games.jpg'}")


if __name__ == "__main__":
    main()
