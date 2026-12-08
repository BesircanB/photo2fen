"""Score the app's corner finder (YOLO first, classical backup) on your photos and ChessReD val.

    python -m src.evaluation.score_board_finder                 # YOLO + backup
    python -m src.evaluation.score_board_finder --no-backup     # YOLO alone, to see what the backup adds

Errors are measured at 1024 px (full-size error * 1024 / longer side), "found" = worst corner <= 8.5 px,
exactly as in evaluate_corners.py and run_classical.py.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.board_finder import CornerFinder
from src.dataset.chessred import photo_ids, read_photo, true_corners
from src.evaluation.evaluate_corners import THRESHOLD_PX, corner_errors
from src.own_board.run_classical import CORNERS_FILE, SPLIT_FILE, find_photo


def score_group(finder: CornerFinder, items) -> dict:
    """items: (photo BGR, true corners full-size) pairs. Returns the summary numbers."""
    errors, methods, seconds = [], [], []
    for photo, truth in items:
        found = finder.find(photo)
        scale = 1024 / max(photo.shape[:2])
        errors.append(np.inf if found.corners is None else corner_errors(found.corners, truth).max() * scale)
        methods.append(found.method)
        seconds.append(found.seconds)
    e = np.array(errors)
    return {
        "photos": len(e),
        "found %": round(100 * float(np.mean(e <= THRESHOLD_PX)), 1),
        "within 16 px %": round(100 * float(np.mean(e <= 16)), 1),
        "gave up %": round(100 * float(np.mean(np.isinf(e))), 1),
        "median px": round(float(np.median(e)), 1),
        "used classical": sum(m == "classical" for m in methods),
        "median s/photo": round(float(np.median(seconds)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score YOLO + classical backup.")
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument("--photos", type=Path, default=CORNERS_FILE.parent, help="folder with your photos + corners.json")
    args = parser.parse_args()

    finder = CornerFinder(use_backup=not args.no_backup)
    split = json.loads(SPLIT_FILE.read_text())
    own_truth = json.loads((args.photos / "corners.json").read_text())

    def own(names):
        for name in names:
            path = next(args.photos.glob(f"*/{name}"))
            yield cv2.imread(str(path)), np.array(own_truth[name], dtype=float)

    def chessred_val():
        truth = true_corners("val")
        for photo_id in photo_ids("val"):
            yield read_photo(photo_id), truth[photo_id]

    groups = {
        "Your 20 practice photos": own(split["practice"]),
        "Your 12 test photos": own(split["test"]),
        "ChessReD val": chessred_val(),
    }
    print(f"{'':26}" + "".join(f"{k:>16}" for k in ["photos", "found %", "within 16 px %", "gave up %",
                                                    "median px", "used classical", "median s/photo"]))
    for name, items in groups.items():
        r = score_group(finder, items)
        print(f"{name:26}" + "".join(f"{v:>16}" for v in r.values()), flush=True)


if __name__ == "__main__":
    main()
