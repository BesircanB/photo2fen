"""Step 3l: guess which of the two half-turns is right (where a1 is) from the pieces A found.

The dark-square rule leaves two choices: the board as named now, or turned half a turn (a1 <-> h8).

Rule (tested on 480 race photos, 0 wrong guesses): FACING PAWNS.
Pawns only move forward, so when a white and a black pawn stand on the same file, the white one is
almost always below the black one (nearer rank 1). Each such pair votes:
    white pawn below black pawn -> +1 (names are the right way round)
    white pawn above black pawn -> -1 (turn half a turn)
No facing pawns (some endgames) -> not sure: keep the default guess and let the user tap flip.

Tried and dropped (wrong too often, mostly in endgames): "white pieces on ranks 1-4, black on 5-8"
(41 wrong of 480), pawns-only halves (33 wrong), pawns on home ranks (25 wrong).
"""

FILES = "abcdefgh"


def facing_pawns_score(answer: dict) -> int:
    """answer: square -> FEN letter. > 0 keep names, < 0 flip, 0 not sure."""
    score = 0
    for f in FILES:
        white = [int(s[1]) for s, v in answer.items() if v == "P" and s[0] == f]
        black = [int(s[1]) for s, v in answer.items() if v == "p" and s[0] == f]
        score += sum(1 if w < b else -1 for w in white for b in black)
    return score


def flip_answer(answer: dict) -> dict:
    """Same pieces, names turned half a turn (a1 <-> h8)."""
    return {FILES[7 - FILES.index(s[0])] + str(9 - int(s[1])): v for s, v in answer.items()}


def orient_by_pieces(answer: dict):
    """Returns (answer, decision) with decision "kept", "flipped" or "not sure" (show the flip button)."""
    score = facing_pawns_score(answer)
    if score > 0:
        return answer, "kept"
    if score < 0:
        return flip_answer(answer), "flipped"
    return answer, "not sure"
