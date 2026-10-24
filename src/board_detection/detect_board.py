"""Run our board detector on a split of ChessReD2K and save the corners it finds.

    python -m src.board_detection.detect_board --split val                  # all 330 val photos
    python -m src.board_detection.detect_board --split val --limit 40       # only the first 40
    python -m src.board_detection.detect_board --split val --debug 6        # + a picture of every stage for 6 photos
    python -m src.board_detection.detect_board --split val --set hough_votes=150   # try a different setting
    python -m src.board_detection.detect_board --split val --workers 1      # one photo at a time (default: all cores but 2)

Saves outputs/classical/<split>_corners.json, which src.evaluation.evaluate_corners scores.
"""
import argparse
import os
import json
import time
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from multiprocessing import Pool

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


def detect_one(photo_id: int, s: Settings) -> tuple[int, list | None, float]:
    """Find the board in one photo: (photo id, 4 corners or None, seconds taken)."""
    img = read_photo(photo_id)
    start = time.perf_counter()
    corners = run_pipeline(img, s).corners
    return photo_id, None if corners is None else corners.tolist(), time.perf_counter() - start


def _quiet_worker() -> None:
    """Each worker uses one thread for OpenCV, so the workers don't fight over the same cores."""
    cv2.setNumThreads(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run our board detector on ChessReD2K photos.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, help="only the first N photos")
    parser.add_argument("--debug", type=int, default=0, help="save stage pictures for N photos spread over the split")
    parser.add_argument("--name", default="", help="suffix for the output file (for tuning runs)")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override settings")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="photos processed at the same time (default: CPU cores - 2)")
    args = parser.parse_args()

    s = settings_from(args.set)
    ids = photo_ids(args.split)[: args.limit]
    truth = true_corners(args.split)
    OUT.mkdir(parents=True, exist_ok=True)

    predictions, seconds = {}, []
    start_all = time.perf_counter()
    with Pool(args.workers, initializer=_quiet_worker) if args.workers > 1 else nullcontext() as pool:
        run = pool.imap(partial(detect_one, s=s), ids, chunksize=4) if pool else map(partial(detect_one, s=s), ids)
        for n, (photo_id, corners, took) in enumerate(run, 1):
            predictions[str(photo_id)] = corners
            seconds.append(took)
            if n % 50 == 0 or n == len(ids):
                gave_up = sum(v is None for v in predictions.values())
                print(f"{n}/{len(ids)} photos, {time.perf_counter() - start_all:.0f} s so far "
                      f"({np.mean(seconds):.2f} s per photo per worker), {gave_up} gave up")

    # Stage pictures for a few photos (redone here, in the main process, so the workers stay simple)
    rows = []
    for photo_id in (ids[:: max(1, len(ids) // args.debug)][: args.debug] if args.debug else []):
        img = read_photo(photo_id)
        rows.append(all_stages_row(img, run_pipeline(img, s), truth.get(photo_id)))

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
