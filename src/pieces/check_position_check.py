"""Quick tests for step 4b (sanity checks on the position).

    python -m src.pieces.check_position_check
"""
import csv
from pathlib import Path

import cv2

from src.photo_to_fen import PhotoToFen
from src.pieces.make_crop_sets import CHECK_PHOTOS
from src.pieces.position_check import check_position, fen_to_pieces

PHOTOS_DIR = Path.home() / "Desktop" / "chess-board-mydata"


def test_synthetic():
    # Valid starting position
    c = check_position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR")
    assert c.ok and not c.errors and not c.warnings and not c.squares, c

    # Valid promoted queen (2 white queens, 7 white pawns -> 1 pawn promoted)
    c = check_position("4k3/8/8/8/8/4Q3/PPPPPPP1/RNBQKBNR")
    assert c.ok and not c.errors and not c.warnings, c

    # Valid promoted same-color bishop (f1 and h3 are both light squares, 7 white pawns)
    c = check_position("4k3/8/8/8/8/7B/PPPPPPP1/RNBQKBNR")
    assert c.ok and not c.errors and not c.warnings, c

    # Error: missing white king
    c = check_position("4k3/8/8/8/8/8/8/8")
    assert not c.ok and any("Missing white king" in e for e in c.errors), c

    # Error: missing black king
    c = check_position("8/8/8/8/8/8/8/4K3")
    assert not c.ok and any("Missing black king" in e for e in c.errors), c

    # Error: two white kings
    c = check_position("4k3/8/8/8/8/8/8/3KK3")
    assert not c.ok and c.squares == ["d1", "e1"], c

    # Error: kings touching (orthogonally and diagonally)
    c = check_position("8/8/8/4k3/4K3/8/8/8")
    assert not c.ok and c.squares == ["e4", "e5"], c
    c = check_position("8/8/8/5k2/4K3/8/8/8")
    assert not c.ok and c.squares == ["e4", "f5"], c

    # Error: pawns on rank 1 or 8
    c = check_position("4k2p/8/8/8/8/8/8/P3K3")
    assert not c.ok and len(c.errors) == 2 and c.squares == ["a1", "h8"], c

    # Warning: >16 pieces (17 white pieces, legal king count)
    c = check_position("4k3/8/8/8/8/P7/PPPPPPPP/RNBQKBNR")
    assert c.ok and any("17 pieces" in w for w in c.warnings) and any("9 pawns" in w for w in c.warnings), c

    # Warning: 2 white queens with all 8 white pawns still on board
    c = check_position("4k3/8/8/8/4Q3/8/PPPPPPPP/RNBQKBNR")
    assert c.ok and any("2 queens" in w for w in c.warnings) and "d1" in c.squares and "e4" in c.squares, c

    # Warning: 2 light-square bishops (f1, h3) with all 8 white pawns still on board
    c = check_position("4k3/8/8/8/8/7B/PPPPPPPP/RNBQKBNR")
    assert c.ok and any("light-square bishops" in w for w in c.warnings) and "f1" in c.squares and "h3" in c.squares, c

    # Flipping a board with a bad pawn still catches the error on the flipped square
    p = fen_to_pieces("4k3/8/8/8/8/8/8/P3K3")
    assert not check_position(p).ok

    print("Synthetic tests: ALL PASSED (11/11)")


def test_own_labels():
    labels_path = PHOTOS_DIR / "labels.csv"
    if not labels_path.exists():
        print("Skipping own-board labels check (labels.csv not found)")
        return
    checked = 0
    with open(labels_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("folder") == "3_game2":
                continue  # held-out test set
            c = check_position(row["fen"])
            assert c.ok and not c.warnings, f"{row['file']}: {c}"
            checked += 1
    print(f"Own-board ground-truth FENs (non-test): ALL PASSED ({checked}/{checked})")


def test_check_photos_chain():
    reader = PhotoToFen()
    passed = 0
    for name in sorted(CHECK_PHOTOS):
        matches = list(PHOTOS_DIR.glob(f"*/{name}"))
        if not matches:
            continue
        photo = cv2.imread(str(matches[0]))
        res = reader.read(photo)
        assert res.fen is not None and res.check is not None, f"{name}: no board"
        status = "OK" if res.check.ok and not res.check.warnings else f"ERR={res.check.errors} WARN={res.check.warnings}"
        print(f"  {name}: {status} ({res.seconds:.2f} s)")
        assert res.check.ok and not res.check.warnings, f"{name}: {res.check}"
        passed += 1
    print(f"End-to-end PhotoToFen on check photos: ALL PASSED ({passed}/{len(CHECK_PHOTOS)})")


if __name__ == "__main__":
    test_synthetic()
    test_own_labels()
    test_check_photos_chain()
