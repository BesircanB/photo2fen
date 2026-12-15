"""Step 4b: sanity checks on a detected chess position before sending it to Stockfish.

Checks are split into two levels (warn-only, never edits the detected pieces):
  - errors:   impossible in chess; Stockfish cannot safely evaluate the board.
              (missing king, 2+ kings of one side, kings touching, pawn on rank 1 or 8)
  - warnings: suspicious or impossible piece counts; Stockfish can still run,
              but the user should double-check the board.
              (>16 pieces/side, >8 pawns/side, extra pieces without missing pawns,
               two same-color bishops when no pawn could have promoted)
"""
from dataclasses import dataclass, field

FILES = "abcdefgh"
VALID_PIECES = set("PNBRQKpnbrqk")


@dataclass
class PositionCheck:
    ok: bool                                      # True when there are no errors (safe for Stockfish)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    squares: list[str] = field(default_factory=list)  # Problem squares to highlight in the app


def fen_to_pieces(fen: str) -> dict[str, str]:
    """Convert a FEN string (piece part or full FEN) into a {square: letter} dict."""
    board_part = fen.strip().split()[0]
    rows = board_part.split("/")
    if len(rows) != 8:
        raise ValueError(f"FEN must have 8 ranks, got {len(rows)}: {fen!r}")
    pieces: dict[str, str] = {}
    for r_idx, row in enumerate(rows):
        rank = 8 - r_idx
        f_idx = 0
        for ch in row:
            if ch.isdigit():
                f_idx += int(ch)
            elif ch in VALID_PIECES:
                if f_idx >= 8:
                    raise ValueError(f"Rank {rank} has more than 8 squares: {row!r}")
                pieces[f"{FILES[f_idx]}{rank}"] = ch
                f_idx += 1
            else:
                raise ValueError(f"Unknown FEN character {ch!r} in {fen!r}")
        if f_idx != 8:
            raise ValueError(f"Rank {rank} has {f_idx} squares instead of 8: {row!r}")
    return pieces


def _square_coords(sq: str) -> tuple[int, int]:
    """Return (file_index 0..7, rank_index 0..7) for a square like 'e4'."""
    return FILES.index(sq[0]), int(sq[1]) - 1


def _is_light_square(sq: str) -> bool:
    """a1 (0, 0) is dark, h1 (7, 0) is light."""
    f, r = _square_coords(sq)
    return (f + r) % 2 == 1


def check_position(pieces: dict[str, str] | str) -> PositionCheck:
    """Run chess sanity checks on a {square: letter} dict or FEN string."""
    if isinstance(pieces, str):
        pieces = fen_to_pieces(pieces)

    errors: list[str] = []
    warnings: list[str] = []
    problem_squares: set[str] = set()

    # 1. Kings: each side must have exactly 1 king
    king_sq: dict[str, str] = {}
    for color, letter in (("white", "K"), ("black", "k")):
        sqs = sorted(sq for sq, p in pieces.items() if p == letter)
        if len(sqs) == 0:
            errors.append(f"Missing {color} king.")
        elif len(sqs) > 1:
            errors.append(
                f"Found {len(sqs)} {color} kings ({', '.join(sqs)}) — maybe a queen was read as a king."
            )
            problem_squares.update(sqs)
        else:
            king_sq[color] = sqs[0]

    # 2. Kings cannot stand next to each other
    if "white" in king_sq and "black" in king_sq:
        wf, wr = _square_coords(king_sq["white"])
        bf, br = _square_coords(king_sq["black"])
        if abs(wf - bf) <= 1 and abs(wr - br) <= 1:
            errors.append(
                f"Kings are next to each other ({king_sq['white']}, {king_sq['black']}) — impossible in chess."
            )
            problem_squares.update((king_sq["white"], king_sq["black"]))

    # 3. Pawns cannot stand on rank 1 or rank 8
    bad_pawns = sorted(sq for sq, p in pieces.items() if p in ("P", "p") and sq[1] in ("1", "8"))
    for sq in bad_pawns:
        color = "White" if pieces[sq] == "P" else "Black"
        errors.append(f"{color} pawn on back row ({sq}) — pawns cannot stand on rank 1 or 8.")
        problem_squares.add(sq)

    # 4. Per-side counts and promotion checks (warnings)
    for color, is_white in (("White", True), ("Black", False)):
        side = {sq: p.upper() for sq, p in pieces.items() if p.isupper() == is_white}
        total = len(side)
        if total > 16:
            warnings.append(f"{color} has {total} pieces (maximum is 16).")

        pawns = sorted(sq for sq, p in side.items() if p == "P")
        if len(pawns) > 8:
            warnings.append(f"{color} has {len(pawns)} pawns (maximum is 8).")
            problem_squares.update(pawns)

        # Extra promoted pieces cannot exceed the number of missing pawns
        max_promotions = max(0, 8 - len(pawns))
        starts = (("Q", "queen", 1), ("R", "rook", 2), ("B", "bishop", 2), ("N", "knight", 2))
        extra_total = 0
        extra_notes: list[str] = []
        extra_sqs: list[str] = []
        for code, name, start_count in starts:
            sqs = sorted(sq for sq, p in side.items() if p == code)
            if len(sqs) > start_count:
                extra_total += len(sqs) - start_count
                extra_notes.append(f"{len(sqs)} {name}s ({', '.join(sqs)})")
                extra_sqs.extend(sqs)

        if extra_total > max_promotions:
            warnings.append(
                f"{color} has too many promoted pieces ({'; '.join(extra_notes)}) "
                f"for {len(pawns)} pawns still on the board."
            )
            problem_squares.update(extra_sqs)

        # Same-color bishops check (only warn if more than 1 on a color exceeds possible promotions)
        bishops = sorted(sq for sq, p in side.items() if p == "B")
        light_b = [sq for sq in bishops if _is_light_square(sq)]
        dark_b = [sq for sq in bishops if not _is_light_square(sq)]
        for sq_color, b_sqs in (("light-square", light_b), ("dark-square", dark_b)):
            if len(b_sqs) > 1 and (len(b_sqs) - 1) > max_promotions:
                warnings.append(
                    f"{color} has {len(b_sqs)} {sq_color} bishops ({', '.join(b_sqs)}) "
                    f"with {len(pawns)} pawns still on the board — check for a mix-up."
                )
                problem_squares.update(b_sqs)

    return PositionCheck(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        squares=sorted(problem_squares),
    )
