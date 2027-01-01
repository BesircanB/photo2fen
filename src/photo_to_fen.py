"""The app chain: one photo in, one FEN + best move out.

    python -m src.photo_to_fen PHOTO.jpg [PHOTO2.jpg ...] [--turn w|b] [--time 0.5] [--no-engine]

Steps:
  1. CornerFinder: 4 board corners (YOLO, classical v7 as backup)
  2. dark-square rule: which corner is a8 (2 choices left: as is, or half a turn)
  3. detector A: piece boxes; each box's foot (bottom middle, lifted 10% of the box height) gives its square
  4. facing pawns: pick the right half-turn; "not sure" if no white and black pawn share a file
  5. sanity check: flag impossible boards (missing/extra king, pawns on rank 1/8) and piece-count warnings
  6. Stockfish (optional CLI step): best move and evaluation for the chosen turn
"""
import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.board_finder import CornerFinder
from src.board_squares.orientation import dark_square_rule
from src.board_squares.squares import SQUARES
from src.model_hub import get_model_path
from src.pieces.a1_from_pieces import orient_by_pieces
from src.pieces.position_check import PositionCheck, check_position

ROOT = Path(__file__).resolve().parents[1]
CLASSES = "PNBRQKpnbrqk"     # detector class ids 0-11
CONF = 0.35                  # keep boxes at least this sure (race 3h)
LIFT = 0.1                   # move the foot up by 10% of the box height (race 3h)
EDGE = 0.5                   # a foot up to half a square outside the board still counts (pieces on the near edge, top-down photos)
FLAT = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])


@dataclass
class Result:
    fen: str | None          # piece placement part of the FEN; None if no board was found
    sure: bool               # False: show "Is White at the bottom?" with the flip button
    corners: np.ndarray | None
    pieces: dict             # square -> FEN letter
    seconds: float
    check: PositionCheck | None = None

    def flipped(self) -> "Result":
        """What the flip button does: turn the position half a turn."""
        from src.pieces.a1_from_pieces import flip_answer
        pieces = flip_answer(self.pieces)
        return Result(to_fen(pieces), True, None if self.corners is None else np.roll(self.corners, 2, axis=0),
                      pieces, self.seconds, check_position(pieces))


def to_fen(pieces: dict) -> str:
    rows = []
    for r in range(8):
        row, empty = "", 0
        for s in SQUARES[8 * r: 8 * r + 8]:
            if s in pieces:
                row += (str(empty) if empty else "") + pieces[s]
                empty = 0
            else:
                empty += 1
        rows.append(row + (str(empty) if empty else ""))
    return "/".join(rows)


def boxes_to_squares(boxes: np.ndarray, corners: np.ndarray) -> dict:
    """boxes: rows of x0, y0, x1, y1, conf, class. Two boxes on one square: the surer one wins."""
    m = cv2.getPerspectiveTransform(np.float32(corners), FLAT)
    best = {}
    for x0, y0, x1, y1, c, k in boxes:
        if c < CONF:
            continue
        x, y = cv2.perspectiveTransform(np.float32([[[(x0 + x1) / 2, y1 - LIFT * (y1 - y0)]]]), m)[0, 0]
        if -EDGE <= x < 8 + EDGE and -EDGE <= y < 8 + EDGE:
            x, y = min(max(x, 0), 7.999), min(max(y, 0), 7.999)
            square = "abcdefgh"[int(x)] + str(8 - int(y))
            if c > best.get(square, (None, 0))[1]:
                best[square] = (CLASSES[int(k)], float(c))
    return {s: v[0] for s, v in best.items()}


class PhotoToFen:
    def __init__(self, detector_path: Path | None = None, device: str = "cpu"):
        self.finder = CornerFinder()
        weights_path = detector_path if detector_path is not None else get_model_path("pieces_A.pt")
        self.detector = YOLO(str(weights_path))
        self.device = device

    def detect_boxes(self, photo: np.ndarray) -> np.ndarray:
        """Run piece detector A once and return (N, 6) rows: x0, y0, x1, y1, conf, cls."""
        r = self.detector.predict(photo, imgsz=1024, conf=0.1, verbose=False, device=self.device)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)
        return np.column_stack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()])

    def read_with_boxes(
        self,
        photo: np.ndarray,
        corners: np.ndarray | None = None,
        boxes: np.ndarray | None = None,
    ) -> tuple[Result, np.ndarray | None]:
        """Read a photo, optionally reusing user-adjusted corners and/or cached piece boxes."""
        t = time.perf_counter()
        if corners is None:
            found = self.finder.find(photo)
            if found.corners is None:
                return Result(None, False, None, {}, time.perf_counter() - t), boxes
            corners = found.corners
        corners, _, _ = dark_square_rule(photo, corners)
        if boxes is None:
            boxes = self.detect_boxes(photo)
        pieces = boxes_to_squares(boxes, corners)
        pieces, decision = orient_by_pieces(pieces)
        if decision == "flipped":
            corners = np.roll(corners, 2, axis=0)
        res = Result(
            to_fen(pieces),
            decision != "not sure",
            corners,
            pieces,
            time.perf_counter() - t,
            check_position(pieces),
        )
        return res, boxes

    def read(self, photo: np.ndarray) -> Result:
        return self.read_with_boxes(photo)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Turn a chessboard photo into a FEN and Stockfish best move.")
    parser.add_argument("photos", nargs="+", help="One or more photo paths")
    parser.add_argument("--turn", choices=("w", "b"), default="w", help="Whose turn it is (w or b, default: w)")
    parser.add_argument("--time", type=float, default=0.5, help="Stockfish thinking time in seconds (default: 0.5)")
    parser.add_argument("--no-engine", action="store_true", help="Skip Stockfish and print FEN only")
    args = parser.parse_args()

    reader = PhotoToFen()
    engine = None
    if not args.no_engine:
        from src.engine import StockfishEngine
        try:
            engine = StockfishEngine()
        except FileNotFoundError as e:
            print(f"Note: Stockfish skipped ({e})")

    try:
        side = "White" if args.turn == "w" else "Black"
        for path in args.photos:
            photo = cv2.imread(path)
            if photo is None:
                print(f"{path}: cannot open this file")
                continue
            res = reader.read(photo)
            if res.fen is None:
                print(f"{path}: no board found ({res.seconds:.2f} s)")
                continue
            note = "" if res.sure else "   NOT SURE which side is White: check it, flip if needed"
            print(f"{path}: {res.fen}  ({res.seconds:.2f} s){note}")
            if res.check is not None:
                for err in res.check.errors:
                    print(f"   ERROR: {err}")
                for warn in res.check.warnings:
                    print(f"   WARN:  {warn}")
            if engine is not None and (res.check is None or res.check.ok):
                ans = engine.analyse(res.fen, turn=args.turn, time_limit=args.time)
                if ans.ok:
                    print(f"   best move ({side}): {ans.best_move_san} ({ans.best_move_uci})  |  eval: {ans.eval_text}  ({ans.seconds:.2f} s)")
                else:
                    print(f"   Stockfish: {ans.error}")
            print(f"   see it: https://lichess.org/editor/{res.fen}_{args.turn}_-_-_0_1")
    finally:
        if engine is not None:
            engine.close()
