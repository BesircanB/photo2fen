"""Step 3h: score the race records (from race.py) for A (several foot rules) and B1.

    python -m src.pieces.score_race RECORDS.pkl
"""
import pickle
import sys
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

from src.board_squares.squares import SQUARES

CLASSES = "PNBRQKpnbrqk"
FLAT = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])


def flipped(square: str) -> str:
    return "abcdefgh"[7 - "abcdefgh".index(square[0])] + str(9 - int(square[1]))


def detector_answer(rec, conf=0.35, lift=0.0):
    """square -> FEN letter. Foot = box bottom middle, lifted by `lift` x box height. Two on one square: surer wins."""
    m = cv2.getPerspectiveTransform(np.float32(rec["corners"]), FLAT)
    best = {}
    for x0, y0, x1, y1, c, k in rec["boxes"]:
        if c < conf:
            continue
        x, y = cv2.perspectiveTransform(np.float32([[[(x0 + x1) / 2, y1 - lift * (y1 - y0)]]]), m)[0, 0]
        if 0 <= x < 8 and 0 <= y < 8:
            sq = "abcdefgh"[int(x)] + str(8 - int(y))
            if c > best.get(sq, (None, 0))[1]:
                best[sq] = (CLASSES[int(k)], c)
    return {s: v[0] for s, v in best.items()}


def mistakes(answer, truth):
    """Wrong squares after 'flip if needed' (the better of the two half-turns)."""
    as_is = sum(answer.get(s) != truth.get(s) for s in SQUARES)
    turned = sum(answer.get(s) != truth.get(flipped(s)) for s in SQUARES)
    return min(as_is, turned)


def table(records, method):
    rows = defaultdict(list)
    for rec in records:
        if "corners" not in rec:
            rows[rec["group"]].append(64)          # board not found: every square counts as wrong
            continue
        rows[rec["group"]].append(mistakes(method(rec), rec["kinds"]))
    out = {}
    for g, m in rows.items():
        m = np.array(m)
        out[g] = {"photos": len(m), "squares right %": round(100 - 100 * m.sum() / (64 * len(m)), 2),
                  "boards 0 mistakes %": round(100 * np.mean(m == 0), 1),
                  "boards ≤1 mistake %": round(100 * np.mean(m <= 1), 1)}
    return pd.DataFrame(out).T


if __name__ == "__main__":
    records = pickle.load(open(sys.argv[1], "rb"))
    pd.set_option("display.width", 200)
    print("Board found:", sum("corners" in r for r in records), "of", len(records))
    for conf in (0.25, 0.35, 0.5):
        for lift in (0.0, 0.05, 0.1, 0.15, 0.2):
            t = table(records, lambda r: detector_answer(r, conf, lift))
            print(f"\nA conf {conf} lift {lift}\n{t.to_string()}")
    print("\nB1\n" + table(records, lambda r: r["B1"]).to_string())
    for key in ("t_corners", "t_A", "t_B1"):
        v = [r[key] for r in records if key in r]
        print(key, "median s", round(float(np.median(v)), 3))
