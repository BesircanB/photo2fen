"""The app chain: one photo in, one FEN out.

    python -m src.photo_to_fen PHOTO.jpg [PHOTO2.jpg ...]

Steps:
  1. CornerFinder: 4 board corners (YOLO, classical v7 as backup)
  2. dark-square rule: which corner is a8 (2 choices left: as is, or half a turn)
  3. detector A: piece boxes; each box's foot (bottom middle, lifted 10% of the box height) gives its square
  4. facing pawns: pick the right half-turn; "not sure" if no white and black pawn share a file
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.board_finder import CornerFinder
from src.board_squares.orientation import dark_square_rule
from src.board_squares.squares import SQUARES
from src.pieces.a1_from_pieces import orient_by_pieces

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

    def flipped(self) -> "Result":
        """What the flip button does: turn the position half a turn."""
        from src.pieces.a1_from_pieces import flip_answer
        pieces = flip_answer(self.pieces)
        return Result(to_fen(pieces), True, None if self.corners is None else np.roll(self.corners, 2, axis=0),
                      pieces, self.seconds)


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
    def __init__(self, detector_path: Path = ROOT / "models" / "pieces_A.pt", device: str = "cpu"):
        self.finder = CornerFinder()
        self.detector = YOLO(str(detector_path))
        self.device = device

    def read(self, photo: np.ndarray) -> Result:
        t = time.perf_counter()
        found = self.finder.find(photo)
        if found.corners is None:
            return Result(None, False, None, {}, time.perf_counter() - t)
        corners, _, _ = dark_square_rule(photo, found.corners)
        r = self.detector.predict(photo, imgsz=1024, conf=0.1, verbose=False, device=self.device)[0]
        boxes = np.column_stack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()])
        pieces = boxes_to_squares(boxes, corners)
        pieces, decision = orient_by_pieces(pieces)
        if decision == "flipped":
            corners = np.roll(corners, 2, axis=0)
        return Result(to_fen(pieces), decision != "not sure", corners, pieces, time.perf_counter() - t)


if __name__ == "__main__":
    reader = PhotoToFen()
    for path in sys.argv[1:]:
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
        print(f"   see it: https://lichess.org/editor/{res.fen}_w_-_-_0_1")
