"""Draw predicted board corners (red) and true corners (green) on photos, in a grid.

    python -m src.evaluation.show_corner_predictions outputs/chesscog/val_corners.json --split val

Saves <predictions folder>/<name>_examples.jpg with found boards on the first row and misses below.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from src.dataset.chessred import read_photo, true_corners
from src.evaluation.evaluate_corners import THRESHOLD_PX, corner_errors, load_predictions

GREEN, RED, WHITE, BLACK = (60, 200, 60), (0, 0, 255), (255, 255, 255), (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TILE = 384


def draw_quad(img: np.ndarray, corners: np.ndarray, color: tuple, thickness: int) -> None:
    cv2.polylines(img, [corners.astype(np.int32)], isClosed=True, color=color, thickness=thickness)
    for x, y in corners:
        cv2.circle(img, (int(x), int(y)), 6, color, -1)


def tile(photo_id: int, predicted: np.ndarray | None, truth: np.ndarray) -> np.ndarray:
    img = read_photo(photo_id)
    draw_quad(img, truth, GREEN, 3)
    if predicted is None:
        label = f"{photo_id}: no answer"
    else:
        draw_quad(img, predicted, RED, 2)
        label = f"{photo_id}: worst corner {corner_errors(predicted, truth).max():.0f} px"
    img = cv2.resize(img, (TILE, TILE))
    cv2.putText(img, label, (8, 26), FONT, 0.6, BLACK, 4)
    cv2.putText(img, label, (8, 26), FONT, 0.6, WHITE, 1)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw predicted vs true corners.")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--per-row", type=int, default=4)
    args = parser.parse_args()

    predictions = load_predictions(args.predictions)
    truth = {k: v for k, v in true_corners(args.split).items() if k in predictions}
    found, missed = [], []
    for photo_id, true in truth.items():
        predicted = predictions[photo_id]
        ok = predicted is not None and corner_errors(predicted, true).max() <= THRESHOLD_PX
        (found if ok else missed).append(photo_id)

    random.seed(0)
    rows = []
    for group in (found, missed[: args.per_row * 2] if len(missed) <= args.per_row * 2 else random.sample(missed, args.per_row * 2)):
        picked = group if len(group) <= args.per_row else random.sample(group, args.per_row)
        for start in range(0, len(picked), args.per_row):
            tiles = [tile(i, predictions[i], truth[i]) for i in picked[start:start + args.per_row]]
            tiles += [np.zeros_like(tiles[0])] * (args.per_row - len(tiles))
            rows.append(np.hstack(tiles))
    out = args.predictions.with_name(args.predictions.stem + "_examples.jpg")
    cv2.imwrite(str(out), np.vstack(rows))
    print(f"found {len(found)}, missed {len(missed)}; saved {out}")


if __name__ == "__main__":
    main()
