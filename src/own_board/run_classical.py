"""Measure our classical board finder on the user's own-board photos.

    python -m src.own_board.run_classical --split practice                  # v6, as tuned on ChessReD
    python -m src.own_board.run_classical --split practice --version v7     # with the own-board fixes
    python -m src.own_board.run_classical --split practice --version v7 --set region_grow=0.05
    python -m src.own_board.run_classical --split test --final     # only once, at the very end

Each photo is shrunk so its longer side is 1024 px (the size the classical settings were tuned
at), the pipeline runs exactly as in detect_board.py, and the 4 corners are scaled back to full size.

Scoring follows src/evaluation/evaluate_corners.py: the worst of the 4 corner errors, after
matching the corners in the best of 8 orders, measured at 1024 scale
(full-size error * 1024 / longer side). "Found" = worst error <= 8.5 px.

Saves to outputs/own_board/classical/<split>/  (<split>_<version>/ for versions other than v6):
    predictions.json      {"photo.jpg": 4 corners in full-size pixels, or null if it gave up}
    <photo>.jpg           green = true outline, red = our outline
    <photo>_steps.jpg     a small picture of every pipeline stage
and one contact sheet next to that folder, <folder name>_sheet.jpg.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.board_detection.draw import all_stages_row
from src.board_detection.pipeline import StageResults, run_pipeline
from src.board_detection.detect_board import settings_from
from src.board_detection.settings import Settings
from src.dataset.chessred import ROOT
from src.evaluation.evaluate_corners import THRESHOLD_PX, corner_errors

PHOTOS = Path(r"C:\Users\besircan\Desktop\chess-board-mydata")
CORNERS_FILE = PHOTOS / "corners.json"          # {"photo.jpg": [a1, h1, h8, a8]} in full-size pixels
SPLIT_FILE = Path(__file__).with_name("split.json")
OUT = ROOT / "outputs" / "own_board" / "classical"
WORK_SIZE = 1024                                # longer side used by the classical finder

GREEN, RED = (0, 200, 0), (0, 0, 255)


def find_photo(name: str) -> Path:
    """The photo's path; it sits in one of the subfolders (1_start, 2_game1, ...)."""
    matches = list(PHOTOS.glob(f"*/{name}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {name} under {PHOTOS}, found {len(matches)}")
    return matches[0]


def detect(photo: np.ndarray, s: Settings) -> tuple[np.ndarray, StageResults, float]:
    """Run the classical finder on a shrunk copy. Returns (small photo, stage results, scale small/full)."""
    scale = WORK_SIZE / max(photo.shape[:2])
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return small, run_pipeline(small, s), scale


def worst_error_1024(predicted_full: np.ndarray | None, truth_full: np.ndarray, scale: float) -> float:
    """Worst corner error in 1024-scale pixels (inf if the finder gave up)."""
    if predicted_full is None:
        return float("inf")
    return float(corner_errors(predicted_full, truth_full).max()) * scale


def outline_picture(photo: np.ndarray, truth: np.ndarray, predicted: np.ndarray | None) -> np.ndarray:
    """Full-size photo with green = true outline + corners, red = predicted outline + corners."""
    p = photo.copy()
    thick = max(3, photo.shape[0] // 400)
    cv2.polylines(p, [truth.astype(np.int32)], True, GREEN, thick * 2)
    for x, y in truth:
        cv2.circle(p, (int(x), int(y)), thick * 4, GREEN, -1)
    if predicted is not None:
        cv2.polylines(p, [predicted.astype(np.int32)], True, RED, thick)
        for x, y in predicted:
            cv2.circle(p, (int(x), int(y)), thick * 3, RED, -1)
    return p


def label(picture: np.ndarray, lines: list[str], color: tuple = (255, 255, 255)) -> np.ndarray:
    """Write a few lines of text in the top-left corner, with a black outline so it is always readable."""
    for i, text in enumerate(lines):
        y = 24 + 24 * i
        cv2.putText(picture, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(picture, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
    return picture


def contact_sheet(thumbs: list[np.ndarray], columns: int = 5) -> np.ndarray:
    """Tile same-size thumbnails into a grid (blank tiles fill the last row)."""
    blank = np.zeros_like(thumbs[0])
    rows = [thumbs[i:i + columns] for i in range(0, len(thumbs), columns)]
    rows[-1] = rows[-1] + [blank] * (columns - len(rows[-1]))
    return np.vstack([np.hstack(row) for row in rows])


def main() -> None:
    parser = argparse.ArgumentParser(description="Classical board finder on the user's own-board photos.")
    parser.add_argument("--split", default="practice", choices=["practice", "test"])
    parser.add_argument("--final", action="store_true", help="needed for --split test (score the test photos once)")
    parser.add_argument("--version", default="v6", choices=["v6", "v7"], help="detector version")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override settings")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test photos are scored only once, at the very end: add --final if that is now")

    names = json.loads(SPLIT_FILE.read_text())[args.split]
    all_truth = json.loads(CORNERS_FILE.read_text())
    s = settings_from([f"version={args.version}", *args.set])
    folder = args.split if args.version == "v6" and not args.set else f"{args.split}_{args.version}"
    out_dir = OUT / folder
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions: dict[str, list | None] = {}
    errors: dict[str, float] = {}
    thumbs = []
    for name in names:
        photo = cv2.imread(str(find_photo(name)))        # imread turns phone photos upright (EXIF)
        truth = np.array(all_truth[name], dtype=float)
        small, r, scale = detect(photo, s)
        predicted = None if r.corners is None else r.corners / scale
        predictions[name] = None if predicted is None else predicted.round(1).tolist()
        errors[name] = worst_error_1024(predicted, truth, scale)

        stem = Path(name).stem
        picture = outline_picture(photo, truth, predicted)
        cv2.imwrite(str(out_dir / f"{stem}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(out_dir / f"{stem}_steps.jpg"), all_stages_row(small, r, truth * scale))

        err = errors[name]
        found = err <= THRESHOLD_PX
        thumb = cv2.resize(picture, (300, round(300 * picture.shape[0] / picture.shape[1])), interpolation=cv2.INTER_AREA)
        text = "gave up" + (f" ({r.stopped_at})" if r.stopped_at else "") if not np.isfinite(err) else f"{err:.1f} px"
        thumbs.append(label(thumb, [stem.removeprefix("IMG_20261206_"), text], (120, 255, 120) if found else (120, 120, 255)))
        print(f"  {name}  worst {text:>18}  found {'yes' if found else 'no'}", flush=True)

    with open(out_dir / "predictions.json", "w") as f:
        json.dump(predictions, f, indent=1)
    sheet_path = OUT / f"{folder}_sheet.jpg"
    cv2.imwrite(str(sheet_path), contact_sheet(thumbs), [cv2.IMWRITE_JPEG_QUALITY, 88])

    e = np.array(list(errors.values()))
    answered = e[np.isfinite(e)]
    print(f"\nClassical finder, own board, {args.split}: {len(e)} photos (errors at 1024 scale)")
    print(f"  found (worst corner <= {THRESHOLD_PX:.1f} px): {100 * np.mean(e <= THRESHOLD_PX):5.1f}%")
    print(f"  within 4 px:                         {100 * np.mean(e <= 4):5.1f}%")
    print(f"  within 16 px:                        {100 * np.mean(e <= 16):5.1f}%")
    print(f"  gave up:                             {100 * np.mean(~np.isfinite(e)):5.1f}%")
    print(f"  median worst error (answered only):  {np.median(answered):.1f} px" if len(answered) else "  median: -")
    print(f"\nsaved {out_dir / 'predictions.json'}, pictures in {out_dir}, sheet {sheet_path}")


if __name__ == "__main__":
    main()
