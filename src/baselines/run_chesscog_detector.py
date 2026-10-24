"""Run chesscog's board corner detector, unchanged, on ChessReD2K photos.

This is our baseline: the existing method we compare our own detector against.

Chesscog's code lives in refs/chesscog (MIT license) and is not modified. This wrapper only:
  - gives it a tiny stand-in for the `recap` config library it imports,
  - adapts one scikit-learn call whose argument was renamed in newer versions (affinity -> metric),
  - computes its line-angle distance matrix in a form NumPy 2 accepts (same values).

    python -m src.baselines.run_chesscog_detector --split val

Saves outputs/chesscog/<split>_corners.json in the format src.evaluation.evaluate_corners reads.
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import yaml
from sklearn.cluster import AgglomerativeClustering

from src.dataset.chessred import ROOT, photo_ids, read_photo

CHESSCOG = ROOT / "refs" / "chesscog"
OUT = ROOT / "outputs" / "chesscog"


class _Config(dict):
    """Stand-in for recap.CfgNode: a dict whose keys can also be read as attributes (cfg.RANSAC.OFFSET_TOLERANCE)."""

    def __getattr__(self, name):
        value = self[name]
        return _Config(value) if isinstance(value, dict) else value


def _load_chesscog_detector():
    """Import chesscog's find_corners without running its package setup (which needs recap)."""
    recap = types.ModuleType("recap")
    recap.URI = str
    recap.CfgNode = _Config
    sys.modules["recap"] = recap

    # Register "chesscog" as a package by its folder only, so its __init__.py (logging, data paths) is skipped
    package = types.ModuleType("chesscog")
    package.__path__ = [str(CHESSCOG / "chesscog")]
    sys.modules["chesscog"] = package

    from chesscog.corner_detection import detect_corners

    # scikit-learn renamed AgglomerativeClustering(affinity=...) to metric=...
    def clustering(*args, affinity=None, **kwargs):
        return AgglomerativeClustering(*args, metric=affinity, **kwargs)
    detect_corners.AgglomerativeClustering = clustering

    # Chesscog's angle metric returns a 1-element array per pair, which NumPy 2 refuses to store as a number.
    # Same math, computed for all pairs at once: column vector vs row vector -> full distance matrix.
    def pairwise_distances(x, y, metric):
        return metric(x, y.T)
    detect_corners.pairwise_distances = pairwise_distances

    with open(CHESSCOG / "config" / "corner_detection.yaml") as f:
        config = _Config(yaml.safe_load(f))
    return detect_corners.find_corners, config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chesscog's corner detector on ChessReD2K.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, help="only the first N photos (for a quick try)")
    args = parser.parse_args()

    find_corners, config = _load_chesscog_detector()
    ids = photo_ids(args.split)[: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)

    predictions, failures, seconds = {}, {}, []
    for n, photo_id in enumerate(ids, 1):
        np.random.seed(photo_id)  # chesscog's RANSAC is random; fix it so runs are repeatable
        start = time.perf_counter()
        try:
            # Chesscog resizes to 1200 px wide inside and returns corners in our 1024-px coordinates
            corners = find_corners(config, read_photo(photo_id))
            predictions[str(photo_id)] = np.asarray(corners).tolist()
        except Exception as error:  # chesscog raises when it can't locate a board
            predictions[str(photo_id)] = None
            failures[str(photo_id)] = f"{type(error).__name__}: {error}"
        seconds.append(time.perf_counter() - start)
        if n % 25 == 0 or n == len(ids):
            print(f"{n}/{len(ids)} photos, {np.mean(seconds):.2f} s per photo, {len(failures)} gave up")

    name = f"{args.split}_corners" + (f"_first{args.limit}" if args.limit else "")
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(predictions, f)
    with open(OUT / f"{name}_failures.json", "w") as f:
        json.dump({"seconds_per_photo": float(np.mean(seconds)), "failures": failures}, f, indent=1)
    print(f"saved {OUT / (name + '.json')}")


if __name__ == "__main__":
    main()
