"""Check the whole step 1 + 2 chain on your own photos: corner finder -> flatten -> a1 -> square names.

    python -m src.board_squares.check_full_chain
    python -m src.board_squares.check_full_chain --photos D:/somewhere/chess-board-mydata

Unlike the other checks, the corners come from the real corner finder (src/board_finder.py, YOLO
with the classical finder as backup), exactly as in the app. The truth is your clicked corners.
    right pair      the a1 the app guesses lies on the true a1 or h8 square (dark-square rule worked)
    a1 guess right  it lies on the true a1 (no flip tap needed)
    squares right   after a flip where needed: the middle of each of the 64 named squares lies on
                    the true square with that name
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.board_finder import CornerFinder
from src.board_squares.datasets import OWN_PHOTOS, own_photos
from src.board_squares.flatten import flatten_board
from src.board_squares.orientation import flip, orient_board
from src.board_squares.squares import SQUARES, square_at, square_center


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=OWN_PHOTOS, help="your own photo folder (with corners.json)")
    args = parser.parse_args()
    with open(args.photos / "labels.csv", newline="", encoding="utf-8") as f:
        sides = {row["file"]: row["side_near_camera"] for row in csv.DictReader(f)}
    finder = CornerFinder()
    for split in ("practice", "test"):
        photos = found = pairs = guesses = squares_right = 0
        seconds = []
        for example in own_photos(split, args.photos):
            photos += 1
            start = time.perf_counter()
            result = finder.find(example.photo)
            if result.corners is None:
                print(f"  {example.name}: corner finder gave up")
                continue
            oriented = orient_board(example.photo, result.corners)
            seconds.append(time.perf_counter() - start)
            found += 1
            truth = flatten_board(example.photo, example.corners)        # a8, h8, h1, a1
            guessed_a1 = square_at(truth, *square_center(oriented.board, "a1"))
            pair_ok, guess_ok = guessed_a1 in ("a1", "h8"), guessed_a1 == "a1"
            pairs += pair_ok
            guesses += guess_ok
            board = oriented.board if guess_ok else flatten_board(example.photo, flip(oriented.corners))
            right = sum(square_at(truth, *square_center(board, name)) == name for name in SQUARES)
            squares_right += right
            if not pair_ok or right < 64:
                print(f"  {example.name} ({sides.get(example.name)}): finder {result.method}, "
                      f"a1 guess lands on {guessed_a1}, squares right {right}/64")
        print(f"{split:<9} {photos} photos | board found {found}/{photos} | right pair {pairs}/{found}"
              f" | a1 guess right {guesses}/{found} (flip needed {found - guesses})"
              f" | squares right {squares_right}/{64 * found} = {100 * squares_right / max(1, 64 * found):.1f}%"
              f" | {np.mean(seconds):.2f} s per photo")


if __name__ == "__main__":
    main()
