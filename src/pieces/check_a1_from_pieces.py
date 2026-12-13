"""Step 3l-2: how often does the facing-pawns rule pick the right half-turn? Uses race records (race.py).

    python -m src.pieces.check_a1_from_pieces RECORDS.pkl
"""
import pickle
import sys

import pandas as pd

from src.board_squares.orientation import white_near_camera
from src.board_squares.squares import SQUARES
from src.pieces.a1_from_pieces import facing_pawns_score, flip_answer
from src.pieces.score_race import detector_answer


def wrong(answer, truth):
    return sum(answer.get(s) != truth.get(s) for s in SQUARES)


def rows(records):
    for r in records:
        if "corners" not in r:
            continue
        ans = detector_answer(r, 0.35, 0.1)
        keep_is_right = wrong(ans, r["kinds"]) <= wrong(flip_answer(ans), r["kinds"])
        score = facing_pawns_score(ans)
        n = len(r["kinds"])
        yield {"group": r["group"], "stage": "≤16 pieces" if n <= 16 else "17-32 pieces", "name": r["name"],
               "right": score != 0 and (score > 0) == keep_is_right,
               "wrong": score != 0 and (score > 0) != keep_is_right,
               "not sure (flip button)": score == 0,
               "old guess right": (white_near_camera(r["corners"]) is r["corners"]) == keep_is_right}


if __name__ == "__main__":
    df = pd.DataFrame(rows(pickle.load(open(sys.argv[1], "rb"))))
    pd.set_option("display.width", 200)
    cols = ["right", "wrong", "not sure (flip button)", "old guess right"]
    for by in ("group", "stage"):
        t = df.groupby(by)[cols].mean() * 100
        t.insert(0, "photos", df.groupby(by).size())
        print(t.round(1).to_string(), "\n")
    print("All:", len(df), "photos;", {c: int(df[c].sum()) for c in cols})
