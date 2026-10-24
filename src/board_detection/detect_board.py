"""Run our board detector on a split of ChessReD2K and save the corners it finds.

    python -m src.board_detection.detect_board --split val                  # all 330 val photos
    python -m src.board_detection.detect_board --split val --limit 40       # only the first 40
    python -m src.board_detection.detect_board --split val --debug 6        # + a picture of every stage for 6 photos
    python -m src.board_detection.detect_board --split val --set hough_votes=150   # try a different setting

Saves outputs/classical/<split>_corners.json, which src.evaluation.evaluate_corners scores.
"""
import argparse
import json
import time
from dataclasses import asdict

import cv2
import numpy as np

from src.board_detection.draw import all_stages_row
from src.board_detection.pipeline import run_pipeline
from src.board_detection.settings import Settings
from src.dataset.chessred import ROOT, photo_ids, read_photo, true_corners

OUT = ROOT / "outputs" / "classical"


def settings_from(overrides: list[str]) -> Settings:
    """Settings with KEY=VALUE overrides applied, e.g. ["hough_votes=150", "blur=7"]."""
    s = Settings()
    for item in overrides:
        key, value = item.split("=")
        setattr(s, key, type(getattr(s, key))(value))
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description="Run our board detector on ChessReD2K photos.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, help="only the first N photos")
    parser.add_argument("--debug", type=int, default=0, help="save stage pictures for N photos spread over the split")
    parser.add_argument("--name", default="", help="suffix for the output file (for tuning runs)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override settings")
    args = parser.parse_args()

    s = settings_from(args.set)
    ids = photo_ids(args.split)[: args.limit]
    truth = true_corners(args.split)
    OUT.mkdir(parents=True, exist_ok=True)
    debug_ids = set(ids[:: max(1, len(ids) // args.debug)][: args.debug]) if args.debug else set()

    predictions, seconds, rows = {}, [], []
    for n, photo_id in enumerate(ids, 1):
        img = read_photo(photo_id)
        start = time.perf_counter()
        result = run_pipeline(img, s)
        seconds.append(time.perf_counter() - start)
        predictions[str(photo_id)] = None if result.corners is None else result.corners.tolist()
        if photo_id in debug_ids:
            rows.append(all_stages_row(img, result, truth.get(photo_id)))
        if n % 50 == 0 or n == len(ids):
            gave_up = sum(v is None for v in predictions.values())
            print(f"{n}/{len(ids)} photos, {np.mean(seconds):.2f} s per photo, {gave_up} gave up")

    name = f"{args.split}_corners{args.name}" + (f"_first{args.limit}" if args.limit else "")
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(predictions, f)
    with open(OUT / f"{name}_settings.json", "w") as f:
        json.dump(asdict(s), f, indent=1)
    if rows:
        cv2.imwrite(str(OUT / f"{name}_steps.jpg"), np.vstack(rows))
        print(f"saved {OUT / (name + '_steps.jpg')}")
    print(f"saved {OUT / (name + '.json')}")


if __name__ == "__main__":
    main()
