"""Step 6b + 6c: live-camera frame filter, stability lock, legal-move tracking, and arrow projection.

What each piece does:
  - sharpness_score(): fast Laplacian variance (~2 ms) to skip shaky/blurry frames before YOLO runs.
  - find_legal_move(): checks with python-chess if a new reading is 1 legal move away from the locked board.
  - project_arrow(): maps Stockfish's (from_sq -> to_sq) through the board homography onto the live image.
  - LiveTracker: locks a position after 3 matching frames (or 2 for a legal move, auto-switching turn),
    remembers the user's Flip tap across frames, and only calls Stockfish when the locked FEN changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from src.board_finder import is_convex
from src.engine import Analysis, DEFAULT_TIME
from src.photo_to_fen import FLAT, Result, to_fen
from src.pieces.a1_from_pieces import flip_answer
from src.pieces.position_check import PositionCheck, check_position

FILES = "abcdefgh"
BLUR_THRESHOLD = 45.0     # Laplacian variance below this = too blurry / moving
INITIAL_LOCK_FRAMES = 3   # consecutive matching frames to lock a brand-new position
LEGAL_MOVE_FRAMES = 2     # consecutive matching frames when the change is 1 legal chess move


def sharpness_score(photo: np.ndarray) -> float:
    """Measure image sharpness using Laplacian variance on a 640-px grayscale copy (~2 ms)."""
    h, w = photo.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else photo
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_valid_board_quad(corners: np.ndarray | None, width: int, height: int) -> bool:
    """Reject glitchy non-convex, clipped, tiny, or wildly stretched 4-corner shapes in Live mode."""
    if corners is None or corners.shape != (4, 2) or not np.isfinite(corners).all():
        return False
    if not is_convex(corners):
        return False
    # All 4 corners should sit inside the image (tiny 5% margin allowed)
    mx, my = 0.05 * width, 0.05 * height
    if (
        (corners[:, 0] < -mx).any() or (corners[:, 0] > width + mx).any()
        or (corners[:, 1] < -my).any() or (corners[:, 1] > height + my).any()
    ):
        return False
    area = float(cv2.contourArea(corners.astype(np.float32)))
    if area < 0.04 * width * height:
        return False
    edges = [float(np.linalg.norm(corners[(i + 1) % 4] - corners[i])) for i in range(4)]
    if min(edges) < 10.0 or (max(edges) / min(edges)) > 3.5:
        return False
    return True


def find_legal_move(old_fen: str, new_fen: str, turn: str) -> tuple[str, str] | None:
    """If new_fen is reached by exactly one legal move from (old_fen, turn), return (uci, san)."""
    if old_fen == new_fen:
        return None
    try:
        board = chess.Board(f"{old_fen} {turn} - - 0 1")
    except ValueError:
        return None
    if not board.is_valid():
        return None
    for move in board.legal_moves:
        san = board.san(move)
        board.push(move)
        if board.board_fen() == new_fen:
            return move.uci(), san
        board.pop()
    return None


def project_arrow(
    corners: np.ndarray | None,
    from_sq: str | None,
    to_sq: str | None,
    width: int,
    height: int,
) -> dict | None:
    """Map chess squares (from_sq -> to_sq) onto normalized [0..1] live-frame coordinates."""
    if corners is None or not from_sq or not to_sq or width <= 0 or height <= 0:
        return None
    try:
        c1, r1 = FILES.index(from_sq[0]) + 0.5, (8 - int(from_sq[1])) + 0.5
        c2, r2 = FILES.index(to_sq[0]) + 0.5, (8 - int(to_sq[1])) + 0.5
    except (ValueError, IndexError):
        return None

    m = cv2.getPerspectiveTransform(FLAT, np.float32(corners))
    pts = np.float32([[[c1, r1], [c2, r2]]])
    mapped = cv2.perspectiveTransform(pts, m)[0]
    return {
        "from": [round(float(mapped[0, 0]) / width, 5), round(float(mapped[0, 1]) / height, 5)],
        "to": [round(float(mapped[1, 0]) / width, 5), round(float(mapped[1, 1]) / height, 5)],
        "from_sq": from_sq,
        "to_sq": to_sq,
    }


@dataclass
class LiveFrameOutput:
    status: str                  # "blurry" | "no_board" | "invalid" | "locking" | "locked"
    hint: str
    sharpness: float
    corners: np.ndarray | None
    arrow: dict | None
    locked_fen: str | None
    locked_pieces: dict[str, str]
    locked_check: PositionCheck | None
    locked_analysis: Analysis | None
    turn: str
    sure: bool
    user_flipped: bool
    last_move_san: str | None
    streak: int
    needed: int
    vision_seconds: float
    engine_ran: bool


@dataclass
class LiveTracker:
    turn: str = "w"
    user_flipped: bool = False
    locked_fen: str | None = None
    locked_pieces: dict[str, str] = field(default_factory=dict)
    locked_check: PositionCheck | None = None
    locked_analysis: Analysis | None = None
    locked_sure: bool = True
    last_move_san: str | None = None
    candidate_fen: str | None = None
    candidate_count: int = 0

    def reset(self) -> None:
        self.locked_fen = None
        self.locked_pieces = {}
        self.locked_check = None
        self.locked_analysis = None
        self.locked_sure = True
        self.last_move_san = None
        self.candidate_fen = None
        self.candidate_count = 0
        self.user_flipped = False

    def _current_arrow(self, corners: np.ndarray | None, width: int, height: int) -> dict | None:
        ans = self.locked_analysis
        if ans is None or not ans.ok:
            return None
        return project_arrow(corners, ans.from_sq, ans.to_sq, width, height)

    def flip(self, run_engine_fn, time_limit: float = DEFAULT_TIME) -> None:
        self.user_flipped = not self.user_flipped
        self.candidate_fen = None
        self.candidate_count = 0
        if self.locked_fen is not None:
            self.locked_pieces = flip_answer(self.locked_pieces)
            self.locked_fen = to_fen(self.locked_pieces)
            self.locked_sure = True
            self.locked_check = check_position(self.locked_pieces)
            self.locked_analysis = (
                run_engine_fn(self.locked_fen, self.turn, time_limit) if self.locked_check.ok else None
            )

    def set_turn(self, turn: str, run_engine_fn, time_limit: float = DEFAULT_TIME) -> None:
        self.turn = turn
        self.candidate_fen = None
        self.candidate_count = 0
        if self.locked_fen is not None and (self.locked_check is None or self.locked_check.ok):
            self.locked_analysis = run_engine_fn(self.locked_fen, self.turn, time_limit)

    def process_frame(
        self,
        photo: np.ndarray,
        read_fn,
        run_engine_fn,
        time_limit: float = DEFAULT_TIME,
        blur_threshold: float = BLUR_THRESHOLD,
    ) -> LiveFrameOutput:
        height, width = photo.shape[:2]
        sharp = sharpness_score(photo)

        # 1. Skip blurry / moving frames immediately before running YOLO
        if sharp < blur_threshold:
            return LiveFrameOutput(
                status="blurry",
                hint="Hold steady (image is blurry)",
                sharpness=round(sharp, 1),
                corners=None,
                arrow=None,
                locked_fen=self.locked_fen,
                locked_pieces=self.locked_pieces,
                locked_check=self.locked_check,
                locked_analysis=self.locked_analysis,
                turn=self.turn,
                sure=self.locked_sure,
                user_flipped=self.user_flipped,
                last_move_san=self.last_move_san,
                streak=self.candidate_count,
                needed=INITIAL_LOCK_FRAMES,
                vision_seconds=0.0,
                engine_ran=False,
            )

        # 2. Read corners + pieces on this sharp frame
        res: Result = read_fn(photo)
        if res.fen is None or not is_valid_board_quad(res.corners, width, height):
            return LiveFrameOutput(
                status="no_board",
                hint="Show the whole board (all 4 corners)",
                sharpness=round(sharp, 1),
                corners=None,
                arrow=None,
                locked_fen=self.locked_fen,
                locked_pieces=self.locked_pieces,
                locked_check=self.locked_check,
                locked_analysis=self.locked_analysis,
                turn=self.turn,
                sure=self.locked_sure,
                user_flipped=self.user_flipped,
                last_move_san=self.last_move_san,
                streak=self.candidate_count,
                needed=INITIAL_LOCK_FRAMES,
                vision_seconds=round(res.seconds, 3),
                engine_ran=False,
            )

        # Remember user's Flip tap across all frames in this live session
        if self.user_flipped:
            res = res.flipped()

        # 3. Same as locked position -> keep Stockfish idle, just re-project arrow on fresh corners
        if self.locked_fen is not None and res.fen == self.locked_fen:
            self.candidate_fen = None
            self.candidate_count = 0
            side = "White" if self.turn == "w" else "Black"
            hint = f"Locked — {side} to move"
            if self.last_move_san:
                hint = f"After {self.last_move_san} — {side} to move"
            return LiveFrameOutput(
                status="locked",
                hint=hint,
                sharpness=round(sharp, 1),
                corners=res.corners,
                arrow=self._current_arrow(res.corners, width, height),
                locked_fen=self.locked_fen,
                locked_pieces=self.locked_pieces,
                locked_check=self.locked_check,
                locked_analysis=self.locked_analysis,
                turn=self.turn,
                sure=self.locked_sure,
                user_flipped=self.user_flipped,
                last_move_san=self.last_move_san,
                streak=INITIAL_LOCK_FRAMES,
                needed=INITIAL_LOCK_FRAMES,
                vision_seconds=round(res.seconds, 3),
                engine_ran=False,
            )

        # 4. Position differs from locked_fen: ignore impossible frames (e.g. hand blocking king)
        if res.check is not None and not res.check.ok:
            return LiveFrameOutput(
                status="invalid",
                hint=f"Hold steady — {res.check.errors[0]}",
                sharpness=round(sharp, 1),
                corners=res.corners,
                arrow=self._current_arrow(res.corners, width, height),
                locked_fen=self.locked_fen,
                locked_pieces=self.locked_pieces,
                locked_check=self.locked_check,
                locked_analysis=self.locked_analysis,
                turn=self.turn,
                sure=self.locked_sure,
                user_flipped=self.user_flipped,
                last_move_san=self.last_move_san,
                streak=self.candidate_count,
                needed=INITIAL_LOCK_FRAMES,
                vision_seconds=round(res.seconds, 3),
                engine_ran=False,
            )

        # 5. Check if this is 1 legal move from the locked board
        legal = find_legal_move(self.locked_fen, res.fen, self.turn) if self.locked_fen else None
        needed = LEGAL_MOVE_FRAMES if legal else INITIAL_LOCK_FRAMES

        if res.fen == self.candidate_fen:
            self.candidate_count += 1
        else:
            self.candidate_fen = res.fen
            self.candidate_count = 1

        # 6. Enough consecutive matching frames -> lock new position & run Stockfish once
        if self.candidate_count >= needed:
            if legal:
                _, move_san = legal
                self.turn = "b" if self.turn == "w" else "w"
                self.last_move_san = move_san
            else:
                self.last_move_san = None

            self.locked_fen = res.fen
            self.locked_pieces = res.pieces
            self.locked_check = res.check
            self.locked_sure = res.sure or self.user_flipped
            self.locked_analysis = run_engine_fn(self.locked_fen, self.turn, time_limit)
            self.candidate_fen = None
            self.candidate_count = 0

            side = "White" if self.turn == "w" else "Black"
            hint = f"Move {self.last_move_san} — {side} to move" if self.last_move_san else f"Locked — {side} to move"
            return LiveFrameOutput(
                status="locked",
                hint=hint,
                sharpness=round(sharp, 1),
                corners=res.corners,
                arrow=self._current_arrow(res.corners, width, height),
                locked_fen=self.locked_fen,
                locked_pieces=self.locked_pieces,
                locked_check=self.locked_check,
                locked_analysis=self.locked_analysis,
                turn=self.turn,
                sure=self.locked_sure,
                user_flipped=self.user_flipped,
                last_move_san=self.last_move_san,
                streak=needed,
                needed=needed,
                vision_seconds=round(res.seconds, 3),
                engine_ran=True,
            )

        # 7. Still confirming stability (1/3, 2/3, or 1/2 for a legal move)
        if legal:
            hint = f"Detected {legal[1]} ({self.candidate_count}/{needed})…"
        else:
            hint = f"Locking position ({self.candidate_count}/{needed})…"
        return LiveFrameOutput(
            status="locking",
            hint=hint,
            sharpness=round(sharp, 1),
            corners=res.corners,
            arrow=self._current_arrow(res.corners, width, height),
            locked_fen=self.locked_fen,
            locked_pieces=self.locked_pieces,
            locked_check=self.locked_check,
            locked_analysis=self.locked_analysis,
            turn=self.turn,
            sure=self.locked_sure,
            user_flipped=self.user_flipped,
            last_move_san=self.last_move_san,
            streak=self.candidate_count,
            needed=needed,
            vision_seconds=round(res.seconds, 3),
            engine_ran=False,
        )
