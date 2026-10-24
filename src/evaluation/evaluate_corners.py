"""Score predicted board corners against the true ChessReD2K corners.

Predictions are a JSON file: {"photo id": [[x, y], [x, y], [x, y], [x, y]] or null}, in 1024-px
coordinates and in any corner order. null means the detector gave up on that photo.

    python -m src.evaluation.evaluate_corners outputs/chesscog/val_corners.json --split val

A board counts as found when all 4 corners are within THRESHOLD_PX of the truth. That is
chesscog's own rule (10 px on 1,200-px images) scaled to our 1,024-px images.
"""
import argparse
import json
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files, no window
import matplotlib.pyplot as plt
import numpy as np

from src.dataset.chessred import true_corners

THRESHOLD_PX = 10 * 1024 / 1200          # ≈ 8.5 px, chesscog's rule at our image size
CURVE_PX = [2, 4, 6, THRESHOLD_PX, 12, 16, 24, 32, 48, 64]

# The 8 ways to walk around a square's corners: 4 starting corners x 2 directions.
# Which corner is a1 doesn't matter here, only whether the 4 points are in the right places.
SQUARE_ORDERS = [p for p in permutations(range(4))
                 if all((p[(i + 1) % 4] - p[i]) % 4 in (1, 3) for i in range(4))]


def corner_errors(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Distance in pixels from each true corner to its matching predicted corner.

    Tries all 8 orders of the predicted corners and keeps the one with the smallest total error,
    so a detector is not punished for listing the corners in a different order.
    """
    best = None
    for order in SQUARE_ORDERS:
        distances = np.linalg.norm(predicted[list(order)] - truth, axis=1)
        if best is None or distances.sum() < best.sum():
            best = distances
    return best


def evaluate(predictions: dict[int, np.ndarray | None], truth: dict[int, np.ndarray]) -> dict:
    """Compare predictions with the truth for every photo in `truth`.

    Returns the per-photo worst-corner error (inf when nothing was predicted) and summary numbers.
    """
    worst = {}
    for photo_id, true in truth.items():
        predicted = predictions.get(photo_id)
        worst[photo_id] = float("inf") if predicted is None else float(corner_errors(np.asarray(predicted), true).max())

    errors = np.array(list(worst.values()))
    detected = errors[np.isfinite(errors)]
    return {
        "photos": len(errors),
        "no_answer": int((~np.isfinite(errors)).sum()),
        "found_pct": 100 * float((errors <= THRESHOLD_PX).mean()),
        "median_worst_corner_px": float(np.median(detected)) if len(detected) else None,
        "curve": {f"{t:.1f}": 100 * float((errors <= t).mean()) for t in CURVE_PX},
        "worst_corner_px": worst,
    }


def print_report(name: str, result: dict) -> None:
    print(f"\n{name}: {result['photos']} photos")
    print(f"  board found (all 4 corners within {THRESHOLD_PX:.1f} px): {result['found_pct']:.1f}%")
    print(f"  no answer: {result['no_answer']}")
    if result["median_worst_corner_px"] is not None:
        print(f"  median worst-corner error (when answered): {result['median_worst_corner_px']:.1f} px")
    print("  found at different limits:  " + "  ".join(f"{k}px {v:.0f}%" for k, v in result["curve"].items()))


def plot_curves(results: dict[str, dict], out_file: Path) -> None:
    """One line per method: % of boards found vs the pixel limit."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, result in results.items():
        ax.plot(CURVE_PX, list(result["curve"].values()), marker="o", label=name)
    ax.axvline(THRESHOLD_PX, color="gray", linestyle="--", linewidth=1)
    ax.text(THRESHOLD_PX + 0.8, 4, "chesscog's rule", color="gray", fontsize=9)
    ax.set_xlabel("limit for the worst corner (px, on 1024-px photos)")
    ax.set_ylabel("boards found (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.close(fig)


def load_predictions(path: Path) -> dict[int, np.ndarray | None]:
    with open(path) as f:
        raw = json.load(f)
    return {int(k): (None if v is None else np.array(v, dtype=float)) for k, v in raw.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score predicted board corners.")
    parser.add_argument("predictions", nargs="+", type=Path, help="one or more predictions JSON files")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--plot", type=Path, help="save a comparison curve to this PNG file")
    parser.add_argument("--only-predicted", action="store_true",
                        help="score only the photos in the file (for quick partial runs)")
    args = parser.parse_args()

    truth = true_corners(args.split)
    results = {}
    for path in args.predictions:
        predictions = load_predictions(path)
        scored = {k: v for k, v in truth.items() if k in predictions} if args.only_predicted else truth
        name = f"{path.parent.name}/{path.stem}"   # e.g. "chesscog/val_corners"
        results[name] = evaluate(predictions, scored)
        print_report(name, results[name])
    if args.plot:
        plot_curves(results, args.plot)
        print(f"\nsaved {args.plot}")


if __name__ == "__main__":
    main()
