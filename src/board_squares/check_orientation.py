"""Check step 2b (dark-square rule + "White near the camera" guess) on all three test sets.

    python -m src.board_squares.check_orientation
    python -m src.board_squares.check_orientation --photos D:/somewhere/chess-board-mydata

For each photo we start from the TRUE corners sorted clockwise exactly like src/board_finder.py
sorts its corners (so the starting corner is random-looking, as in the app), then run orient_board.
    right pair   the flat board's bottom-left is a1 or h8 (what the dark-square rule promises)
    a1 guess     the bottom-left is really a1, so no flip tap would be needed
    strength     how much darker the dark squares are (gray levels); the smallest ones are shown

Saves outputs/board_squares/orientation_weakest.jpg: the least sure photos of each set, flat board
as the code turned it, with the strength and whether the pair (and the a1 guess) was right.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.board_squares.datasets import OWN_PHOTOS, chessred_val, order_clockwise, own_photos, renders_val
from src.board_squares.flatten import draw_grid
from src.board_squares.orientation import orient_board
from src.dataset.chessred import ROOT

OUT = ROOT / "outputs" / "board_squares"
SHOW_WEAKEST = 4      # per test set


def same_point(a: np.ndarray, b: np.ndarray) -> bool:
    return float(np.linalg.norm(a - b)) < 1e-3


def check(title: str, examples) -> tuple[str, list]:
    results = []      # (strength, pair right, a1 right, name, flat image)
    for example in examples:
        start = order_clockwise(example.corners)
        oriented = orient_board(example.photo, start)
        bottom_left = oriented.corners[3]
        a1, h8 = example.corners[3], example.corners[1]
        pair_ok = same_point(bottom_left, a1) or same_point(bottom_left, h8)
        results.append((oriented.strength, pair_ok, same_point(bottom_left, a1), example.name, oriented.board.image))
    n = len(results)
    if n == 0:
        return f"{title:<16} no photos found", []
    pairs = sum(r[1] for r in results)
    a1s = sum(r[2] for r in results)
    strengths = np.array([r[0] for r in results])
    line = (f"{title:<16} {n:>4} photos | right pair {pairs}/{n} = {100 * pairs / n:.1f}%"
            f" | a1 guess right {a1s}/{n} = {100 * a1s / n:.1f}% (flip needed {n - a1s})"
            f" | strength min {strengths.min():.0f}, median {np.median(strengths):.0f}")
    weakest = sorted(results, key=lambda r: (r[1], r[0]))[:SHOW_WEAKEST]   # wrong ones first, then least sure
    return line, [(title, *r) for r in weakest]


def tile(title, strength, pair_ok, a1_ok, name, flat) -> np.ndarray:
    img = cv2.resize(draw_grid(flat), (300, 300), interpolation=cv2.INTER_AREA)
    cv2.putText(img, "a1?", (4, 292), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    head = np.full((58, 300, 3), 255, np.uint8)
    verdict = ("pair RIGHT" if pair_ok else "pair WRONG") + (", a1 right" if a1_ok else (", needs flip" if pair_ok else ""))
    cv2.putText(head, f"{title} {name[:16]}", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(head, f"strength {strength:.0f}: {verdict}", (4, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 140, 0) if pair_ok else (0, 0, 255), 2)
    return np.vstack([head, img])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, default=OWN_PHOTOS, help="your own photo folder (with corners.json)")
    parser.add_argument("--split", default="practice", help="which of your photos: practice (default) or test")
    args = parser.parse_args()
    sets = [("ChessReD", chessred_val()), ("Render", renders_val())]
    if (args.photos / "corners.json").exists():
        sets.append(("Your board", own_photos(args.split, args.photos)))
    else:
        print(f"Skipping your photos: no corners.json in {args.photos}")
    rows = []
    for title, examples in sets:
        line, weakest = check(title, examples)
        print(line)
        if weakest:
            tiles = [tile(*w) for w in weakest]
            tiles += [np.full_like(tiles[0], 255)] * (SHOW_WEAKEST - len(tiles))
            rows.append(np.hstack([np.hstack([t, np.full((t.shape[0], 10, 3), 255, np.uint8)]) for t in tiles]))
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "orientation_weakest.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Picture: {OUT / 'orientation_weakest.jpg'}")


if __name__ == "__main__":
    main()
