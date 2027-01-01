"""Step 4c: ask Stockfish for the best move and evaluation of a chess position.

    python -m src.engine "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR" w

Uses python-chess to talk to the local Stockfish executable in tools/stockfish/.
Scores are always from White's point of view (+ means White is better, - means Black is better).
"""
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

from src.pieces.position_check import check_position

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TIME = 0.5  # seconds per position (strong on CPU, feels instant, keeps laptop cool)


@dataclass
class Analysis:
    ok: bool
    best_move_uci: str | None = None   # e.g. "e2e4" (for drawing the arrow in the app)
    best_move_san: str | None = None   # e.g. "e4" or "Nf3" (for humans to read)
    from_sq: str | None = None         # e.g. "e2"
    to_sq: str | None = None           # e.g. "e4"
    eval_cp: int | None = None         # centipawns from White's view (100 = 1 pawn); None on mate
    mate: int | None = None            # moves to mate from White's view (+White, -Black)
    eval_text: str = ""                # e.g. "+1.4", "-0.8", "0.0", "+M3", "-M2"
    turn: str = "w"
    seconds: float = 0.0
    error: str | None = None


def find_stockfish(root: Path = ROOT) -> Path:
    """Locate Stockfish across Docker/Linux (apt install stockfish) and Windows (tools/stockfish/)."""
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    for candidate in (shutil.which("stockfish"), "/usr/games/stockfish", "/usr/bin/stockfish"):
        if candidate and Path(candidate).exists():
            return Path(candidate)

    base = root / "tools" / "stockfish"
    if base.exists():
        matches = sorted(base.rglob("*stockfish*.exe"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        "Stockfish executable not found. On Linux/Docker install 'stockfish'; "
        f"on Windows unzip it into {base} or set STOCKFISH_PATH."
    )


def format_eval(score: chess.engine.PovScore) -> tuple[int | None, int | None, str]:
    """Convert a python-chess score into (eval_cp, mate, eval_text) from White's view."""
    white = score.white()
    if white.is_mate():
        m = white.mate()
        sign = "+" if m > 0 else "-"
        return None, m, f"{sign}M{abs(m)}"
    cp = white.score()
    if cp is None:
        return None, None, ""
    pawns = cp / 100.0
    if abs(pawns) < 0.05:
        text = "0.0"
    else:
        text = f"{pawns:+.1f}"
    return cp, None, text


def build_full_fen(fen: str, turn: str = "w") -> str:
    """Accept either a piece-only FEN or a full FEN and ensure side-to-move is set."""
    turn = turn.lower().strip()
    if turn not in ("w", "b"):
        raise ValueError(f"turn must be 'w' or 'b', got {turn!r}")
    parts = fen.strip().split()
    if len(parts) == 1:
        return f"{parts[0]} {turn} - - 0 1"
    parts[1] = turn
    return " ".join(parts)


class StockfishEngine:
    """Keeps one Stockfish process open so multiple queries are fast."""

    def __init__(self, path: Path | None = None, threads: int = 2, hash_mb: int = 64):
        self.path = Path(path) if path is not None else find_stockfish()
        self._engine = chess.engine.SimpleEngine.popen_uci(str(self.path))
        # Light CPU settings: plenty strong for 0.5 s while keeping the laptop cool
        self._engine.configure({"Threads": threads, "Hash": hash_mb})

    def close(self):
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    def __enter__(self) -> "StockfishEngine":
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def analyse(self, fen: str, turn: str = "w", time_limit: float = DEFAULT_TIME) -> Analysis:
        t0 = time.perf_counter()
        piece_part = fen.strip().split()[0]

        # 1. Our step 4b sanity checks first
        pos = check_position(piece_part)
        if not pos.ok:
            return Analysis(ok=False, turn=turn, seconds=time.perf_counter() - t0, error="; ".join(pos.errors))

        # 2. Full chess legality check for this turn
        try:
            full_fen = build_full_fen(fen, turn)
            board = chess.Board(full_fen)
        except ValueError as e:
            return Analysis(ok=False, turn=turn, seconds=time.perf_counter() - t0, error=str(e))

        status = board.status()
        if status & chess.STATUS_OPPOSITE_CHECK:
            other = "Black" if turn == "w" else "White"
            return Analysis(
                ok=False,
                turn=turn,
                seconds=time.perf_counter() - t0,
                error=f"{other}'s king is already in check — check whose turn it is.",
            )
        if not board.is_valid():
            return Analysis(
                ok=False,
                turn=turn,
                seconds=time.perf_counter() - t0,
                error=f"Illegal chess position (status={status}).",
            )
        if board.is_game_over():
            if board.is_checkmate():
                winner = "Black" if turn == "w" else "White"
                return Analysis(
                    ok=False,
                    turn=turn,
                    seconds=time.perf_counter() - t0,
                    error=f"Checkmate — {winner} already won.",
                )
            return Analysis(
                ok=False,
                turn=turn,
                seconds=time.perf_counter() - t0,
                error="Game is already over (stalemate or insufficient material).",
            )

        # 3. Ask Stockfish
        info = self._engine.analyse(board, chess.engine.Limit(time=time_limit))
        pv = info.get("pv") or []
        if not pv:
            return Analysis(
                ok=False,
                turn=turn,
                seconds=time.perf_counter() - t0,
                error="Stockfish returned no move.",
            )
        move = pv[0]
        uci = move.uci()
        san = board.san(move)
        eval_cp, mate, eval_text = format_eval(info["score"])
        return Analysis(
            ok=True,
            best_move_uci=uci,
            best_move_san=san,
            from_sq=uci[:2],
            to_sq=uci[2:4],
            eval_cp=eval_cp,
            mate=mate,
            eval_text=eval_text,
            turn=turn,
            seconds=time.perf_counter() - t0,
        )


def best_move(fen: str, turn: str = "w", time_limit: float = DEFAULT_TIME) -> Analysis:
    """One-shot helper for quick CLI use."""
    with StockfishEngine() as sf:
        return sf.analyse(fen, turn=turn, time_limit=time_limit)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m src.engine "FEN" [w|b]')
        sys.exit(1)
    fen_arg = sys.argv[1]
    turn_arg = sys.argv[2] if len(sys.argv) > 2 else "w"
    res = best_move(fen_arg, turn=turn_arg)
    if not res.ok:
        print(f"ERROR: {res.error}")
        sys.exit(1)
    side = "White" if res.turn == "w" else "Black"
    print(f"Turn: {side} | Best move: {res.best_move_san} ({res.best_move_uci}) | Eval: {res.eval_text} ({res.seconds:.2f} s)")
