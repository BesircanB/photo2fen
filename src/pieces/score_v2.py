"""Step 3k5: compare Old Model A vs New Model A v2 on the 480 race photos + 12 held-out test photos,
and re-test B1 as a fallback for Model A v2.

Reuses the saved CornerFinder corners, Old A boxes, and B1 predictions from
outputs/step3/race/race_records.pkl so the 480-photo race takes ~2 min on CPU.

    python -m src.pieces.score_v2
"""
import csv
import json
import pickle
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from src.board_finder import CornerFinder
from src.board_squares.crops import tall_crops
from src.board_squares.datasets import CHESSRED_LETTERS, renders_val
from src.board_squares.orientation import dark_square_rule
from src.board_squares.squares import SQUARES
from src.pieces.a1_from_pieces import orient_by_pieces
from src.pieces.make_crop_sets import CHECK_PHOTOS, fen_to_kinds
from src.pieces.race import CLS_LETTER
from src.pieces.score_race import CLASSES, FLAT, flipped, mistakes

ROOT = Path(__file__).resolve().parents[2]
PHOTOS_DIR = Path.home() / "Desktop" / "chess-board-mydata"
VAL_ZIP = ROOT / "outputs/step3/chessred_val.zip"
ANNOTATIONS = ROOT / "data/chessred/annotations.json"
OLD_RECORDS = ROOT / "outputs/step3/race/race_records.pkl"
OUT_RECORDS = ROOT / "outputs/step3/race/race_v2_records.pkl"
CONF = 0.35
LIFT = 0.10


def detector_answer_with_conf(boxes: np.ndarray, corners: np.ndarray, conf: float = CONF, lift: float = LIFT):
    """Returns (square -> letter, square -> conf)."""
    m = cv2.getPerspectiveTransform(np.float32(corners), FLAT)
    best = {}
    for x0, y0, x1, y1, c, k in boxes:
        if c < conf:
            continue
        x, y = cv2.perspectiveTransform(np.float32([[[(x0 + x1) / 2, y1 - lift * (y1 - y0)]]]), m)[0, 0]
        if 0 <= x < 8 and 0 <= y < 8:
            sq = "abcdefgh"[int(x)] + str(8 - int(y))
            if c > best.get(sq, (None, 0))[1]:
                best[sq] = (CLASSES[int(k)], float(c))
    return {s: v[0] for s, v in best.items()}, {s: v[1] for s, v in best.items()}


def fallback_answer(boxes: np.ndarray, corners: np.ndarray, b1: dict, b1_conf: dict, a_low: float, b1_high: float):
    """Use A's answer, except when A is unsure (< a_low) or empty and B1 is very sure (>= b1_high)."""
    ans, confs = detector_answer_with_conf(boxes, corners)
    out = dict(ans)
    for sq in SQUARES:
        if sq in ans:
            if confs[sq] < a_low and b1_conf.get(sq, 0.0) >= b1_high:
                if b1[sq] is None:
                    out.pop(sq, None)
                else:
                    out[sq] = b1[sq]
        else:
            if b1.get(sq) is not None and b1_conf.get(sq, 0.0) >= b1_high:
                out[sq] = b1[sq]
    return out


def load_race_photos():
    """Yield (group, name, photo) in the exact order of race.py."""
    with open(PHOTOS_DIR / "labels.csv", newline="", encoding="utf-8") as f:
        fens = {r["file"]: r["fen"] for r in csv.DictReader(f)}
    for name in sorted(CHECK_PHOTOS):
        yield "Your 4 check photos", name, cv2.imread(str(next(PHOTOS_DIR.glob(f"*/{name}"))))
    for e in renders_val():
        yield "Renders val", e.name, e.photo
    a = json.loads(ANNOTATIONS.read_text())
    images = {i["id"]: i for i in a["images"]}
    with zipfile.ZipFile(VAL_ZIP) as z:
        for i in a["splits"]["chessred2k"]["val"]["image_ids"]:
            photo = cv2.imdecode(np.frombuffer(z.read(images[i]["path"]), np.uint8), cv2.IMREAD_COLOR)
            yield "ChessReD val", images[i]["file_name"], photo


def summarize(records, method_fn):
    rows = defaultdict(list)
    for rec in records:
        if "corners" not in rec:
            rows[rec["group"]].append(64)
            continue
        rows[rec["group"]].append(mistakes(method_fn(rec), rec["kinds"]))
    out = {}
    for g, m in rows.items():
        m = np.array(m)
        out[g] = {
            "photos": len(m),
            "wrong squares": int(m.sum()),
            "squares right %": round(100 - 100 * m.sum() / (64 * len(m)), 2),
            "boards 0 mistakes %": round(100 * np.mean(m == 0), 1),
            "boards <=1 mistake %": round(100 * np.mean(m <= 1), 1),
        }
    return pd.DataFrame(out).T


def best_aligned_diff(ans: dict, truth: dict):
    """Return list of (sq, truth_letter, pred_letter) after best half-turn alignment."""
    as_is = [(s, truth.get(s), ans.get(s)) for s in SQUARES if ans.get(s) != truth.get(s)]
    turned = [(s, truth.get(flipped(s)), ans.get(s)) for s in SQUARES if ans.get(s) != truth.get(flipped(s))]
    return as_is if len(as_is) <= len(turned) else turned


def main():
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models/pieces_A_v2.pt"
    tag = sys.argv[2] if len(sys.argv) > 2 else "v2"
    out_records = ROOT / f"outputs/step3/race/race_{tag}_records.pkl"

    t0 = time.perf_counter()
    det_old = YOLO(str(ROOT / "models/pieces_A.pt"))
    det_v2 = YOLO(str(model_path))
    cls_b1 = YOLO(str(ROOT / "models/pieces_B1.pt"))
    finder = CornerFinder()

    # 1. Run candidate model on the 480 race photos (reusing saved corners, Old A, B1)
    records = pickle.load(open(OLD_RECORDS, "rb"))
    by_key = {(r["group"], r["name"]): r for r in records}
    print(f"Loaded {len(records)} race records. Running Model A {tag} ({model_path.name}) on 480 race photos...", flush=True)

    for n, (group, name, photo) in enumerate(load_race_photos(), 1):
        rec = by_key[(group, name)]
        if "corners" in rec:
            t = time.perf_counter()
            r = det_v2.predict(photo, imgsz=1024, conf=0.1, verbose=False, device="cpu")[0]
            rec["t_A_v2"] = time.perf_counter() - t
            rec["boxes_v2"] = np.column_stack([r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy()])
        if n % 40 == 0 or n == len(records):
            print(f"  race: {n}/{len(records)} ({time.perf_counter() - t0:.0f}s)", flush=True)

    # 2. Run Old A, New A v2, and B1 on the 12 held-out test photos (3_game2)
    split = json.loads((ROOT / "src/own_board/split.json").read_text())
    with open(PHOTOS_DIR / "labels.csv", newline="", encoding="utf-8") as f:
        fens = {r["file"]: r["fen"] for r in csv.DictReader(f)}

    test_records = []
    test_tiles = []
    print(f"\nScoring {len(split['test'])} held-out test photos (3_game2)...", flush=True)
    for name in split["test"]:
        path = next(PHOTOS_DIR.glob(f"*/{name}"))
        photo = cv2.imread(str(path))
        kinds = fen_to_kinds(fens[name])
        rec = {"group": "Your 12 test photos", "name": name, "kinds": kinds}
        found = finder.find(photo)
        if found.corners is not None:
            corners, board, _ = dark_square_rule(photo, found.corners)
            rec["corners"] = corners
            r_old = det_old.predict(photo, imgsz=1024, conf=0.1, verbose=False, device="cpu")[0]
            rec["boxes"] = np.column_stack([r_old.boxes.xyxy.numpy(), r_old.boxes.conf.numpy(), r_old.boxes.cls.numpy()])
            t = time.perf_counter()
            r_v2 = det_v2.predict(photo, imgsz=1024, conf=0.1, verbose=False, device="cpu")[0]
            rec["t_A_v2"] = time.perf_counter() - t
            rec["boxes_v2"] = np.column_stack([r_v2.boxes.xyxy.numpy(), r_v2.boxes.conf.numpy(), r_v2.boxes.cls.numpy()])
            crops = tall_crops(photo, board, "upright")
            b1_res = cls_b1.predict([crops[s] for s in SQUARES], imgsz=224, verbose=False, device="cpu")
            rec["B1"] = {s: CLS_LETTER[cls_b1.names[res.probs.top1]] for s, res in zip(SQUARES, b1_res)}
            rec["B1_conf"] = {s: float(res.probs.top1conf) for s, res in zip(SQUARES, b1_res)}

            ans_old, _ = detector_answer_with_conf(rec["boxes"], corners)
            ans_v2, _ = detector_answer_with_conf(rec["boxes_v2"], corners)
            diff_old = best_aligned_diff(ans_old, kinds)
            diff_v2 = best_aligned_diff(ans_v2, kinds)
            _, dec_v2 = orient_by_pieces(ans_v2)
            rec["diff_old"] = diff_old
            rec["diff_v2"] = diff_v2
            rec["a1_v2"] = dec_v2
            print(f"  {name}: Old A {len(diff_old)} wrong | New A v2 {len(diff_v2)} wrong | a1={dec_v2}", flush=True)

            # Visual tile for New A v2
            vis = r_v2.plot(line_width=2, font_size=10)
            h, w = vis.shape[:2]
            tile = cv2.resize(vis, (720, int(720 * h / w)))
            banner = f"{name[-10:-4]} | Old:{len(diff_old)} err -> {tag}:{len(diff_v2)} err"
            color = (0, 200, 0) if len(diff_v2) == 0 else (0, 140, 255)
            cv2.rectangle(tile, (0, 0), (720, 36), (20, 22, 26), -1)
            cv2.putText(tile, banner, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
            if diff_v2:
                err_txt = ", ".join(f"{sq}:{t or '.'}->{p or '.'}" for sq, t, p in diff_v2[:4])
                cv2.rectangle(tile, (0, tile.shape[0] - 32), (720, tile.shape[0]), (20, 22, 26), -1)
                cv2.putText(tile, err_txt, (10, tile.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 180, 255), 2)
            test_tiles.append(tile)
        test_records.append(rec)

    all_records = records + test_records
    with open(out_records, "wb") as f:
        pickle.dump(all_records, f)

    # Save 12-test-photos visual sheet
    max_h = max(t.shape[0] for t in test_tiles)
    padded = [cv2.copyMakeBorder(t, 0, max_h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 22, 26)) for t in test_tiles]
    sheet = np.vstack([np.hstack(padded[i:i + 4]) for i in range(0, len(padded), 4)])
    sheet_path = ROOT / f"outputs/step3/3k5_test_mistakes_{tag}.jpg"
    cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])

    # Tables
    pd.set_option("display.width", 220)
    t_old = summarize(all_records, lambda r: detector_answer_with_conf(r["boxes"], r["corners"])[0])
    t_v2 = summarize(all_records, lambda r: detector_answer_with_conf(r["boxes_v2"], r["corners"])[0])
    t_fb = summarize(all_records, lambda r: fallback_answer(r["boxes_v2"], r["corners"], r["B1"], r["B1_conf"], 0.60, 0.90))

    print("\n=== OLD MODEL A (conf=0.35, lift=0.10) ===")
    print(t_old.to_string())
    print(f"\n=== NEW MODEL A {tag} (conf=0.35, lift=0.10) ===")
    print(t_v2.to_string())
    print(f"\n=== NEW MODEL A {tag} + B1 FALLBACK (A<0.60 or empty, B1>=0.90) ===")
    print(t_fb.to_string())

    print(f"\n--- Test photo mistake details (Old A vs New A {tag}) ---")
    for r in test_records:
        if r["diff_old"] or r["diff_v2"]:
            o = ", ".join(f"{sq}:{t or '.'}->{p or '.'}" for sq, t, p in r["diff_old"]) or "perfect"
            v = ", ".join(f"{sq}:{t or '.'}->{p or '.'}" for sq, t, p in r["diff_v2"]) or "perfect"
            print(f"  {r['name']}: Old=[{o}] | {tag}=[{v}]")

    med_v2 = float(np.median([r["t_A_v2"] for r in all_records if "t_A_v2" in r]))
    print(f"\nMedian CPU time for Model A {tag}: {med_v2:.3f} s/photo (total run: {time.perf_counter() - t0:.0f} s)")

    # Write HTML results page
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>3k5: Old Model A vs New Model A {tag}</title>
<style>
  body {{ font-family: Inter, system-ui, sans-serif; margin: 24px; background: #111316; color: #e9ecee; max-width: 1300px; }}
  h1, h2 {{ margin: 0 0 12px; }} h2 {{ margin-top: 28px; }}
  p {{ color: #b0b8c0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0 24px; font-size: 14px; }}
  th, td {{ border-bottom: 1px solid #262a2e; padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #9aa0a6; }}
  img {{ max-width: 100%; border-radius: 6px; border: 1px solid #2b3036; }}
</style></head><body>
<h1>3k5 — Old Model A vs New Model A {tag}</h1>
<p>Full app chain on CPU (<code>conf=0.35</code>, <code>lift=0.10</code>). Median Model A {tag} time: <b>{med_v2:.3f} s/photo</b>.</p>
<h2>1. Old Model A</h2>
{t_old.to_html()}
<h2>2. New Model A {tag}</h2>
{t_v2.to_html()}
<h2>3. New Model A {tag} + B1 fallback (A &lt; 0.60 or empty, B1 &ge; 0.90)</h2>
{t_fb.to_html()}
<h2>4. Your 12 held-out test photos (New Model A {tag})</h2>
<img src="3k5_test_mistakes_{tag}.jpg" alt="12 test photos">
</body></html>"""
    (ROOT / f"outputs/step3/3k5_results_{tag}.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
