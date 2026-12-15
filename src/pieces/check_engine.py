"""Quick tests for step 4c (Stockfish: best move and evaluation).

    python -m src.pieces.check_engine
"""
from pathlib import Path

import cv2

from src.engine import StockfishEngine
from src.photo_to_fen import PhotoToFen
from src.pieces.make_crop_sets import CHECK_PHOTOS

PHOTOS_DIR = Path.home() / "Desktop" / "chess-board-mydata"


def test_known_positions(sf: StockfishEngine):
    # 1. White mate in 1 (Re8#)
    a = sf.analyse("6k1/5ppp/8/8/8/8/5PPP/4R1K1", turn="w", time_limit=0.2)
    assert a.ok and a.best_move_uci == "e1e8" and a.best_move_san == "Re8#" and a.mate == 1 and a.eval_text == "+M1", a

    # 2. Black mate in 1 (Re1#)
    a = sf.analyse("4r1k1/5ppp/8/8/8/8/5PPP/6K1", turn="b", time_limit=0.2)
    assert a.ok and a.best_move_uci == "e8e1" and a.best_move_san == "Re1#" and a.mate == -1 and a.eval_text == "-M1", a

    # 3. Starting position (roughly equal, valid move)
    a = sf.analyse("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", turn="w", time_limit=0.5)
    assert a.ok and a.best_move_uci and a.best_move_san and a.eval_cp is not None and -100 <= a.eval_cp <= 150, a
    print(f"  Start pos: {a.best_move_san} ({a.best_move_uci}) | eval {a.eval_text} ({a.seconds:.2f} s)")

    # 4. Illegal board: missing white king
    a = sf.analyse("4k3/8/8/8/8/8/8/8", turn="w", time_limit=0.2)
    assert not a.ok and "Missing white king" in (a.error or ""), a

    # 5. Illegal turn: Black's king is already in check on White's turn
    a = sf.analyse("4k3/8/8/8/8/8/4R3/4K3", turn="w", time_limit=0.2)
    assert not a.ok and "already in check" in (a.error or ""), a

    print("Known position tests: ALL PASSED (5/5)")


def test_check_photos(sf: StockfishEngine):
    reader = PhotoToFen()
    passed = 0
    for name in sorted(CHECK_PHOTOS):
        matches = list(PHOTOS_DIR.glob(f"*/{name}"))
        if not matches:
            continue
        photo = cv2.imread(str(matches[0]))
        res = reader.read(photo)
        assert res.fen is not None and res.check is not None and res.check.ok, f"{name}: {res}"
        ans = sf.analyse(res.fen, turn="w", time_limit=0.5)
        assert ans.ok and ans.best_move_uci and ans.best_move_san, f"{name}: {ans}"
        print(
            f"  {name}: best={ans.best_move_san} ({ans.best_move_uci}) | eval={ans.eval_text} "
            f"| read={res.seconds:.2f}s + sf={ans.seconds:.2f}s"
        )
        passed += 1
    print(f"End-to-end photo -> FEN -> Stockfish on check photos: ALL PASSED ({passed}/{len(CHECK_PHOTOS)})")


if __name__ == "__main__":
    with StockfishEngine() as engine:
        test_known_positions(engine)
        test_check_photos(engine)
