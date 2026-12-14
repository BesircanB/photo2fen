"""Step 3k2: label the 24 new own-board photos automatically.

1. Matches the 24 photos in 5_kings_queens .. 8_dark_squares (sorted by file time)
   to own_board/more_photos_positions.csv and appends them to labels.csv.
2. Finds the 4 board corners with CornerFinder + dark_square_rule, picks the right
   half-turn (a1 vs h8) using side_near_camera, and cross-checks it with Detector A
   against the true FEN. Saves [a1, h1, h8, a8] into corners.json.
3. Generates automatic piece boxes (same cylinder method as src/pieces/auto_boxes.py)
   and saves YOLO labels + picture sheets for visual inspection.

    python -m src.pieces.label_new_photos
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.board_finder import CornerFinder
from src.board_squares.camera import board_camera
from src.board_squares.flatten import flatten_board
from src.board_squares.orientation import dark_square_rule, flip
from src.photo_to_fen import boxes_to_squares
from src.pieces.auto_boxes import CLASSES, piece_box
from src.pieces.make_crop_sets import fen_to_kinds

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path.home() / "Desktop" / "chess-board-mydata"
GUIDE_CSV = ROOT / "own_board" / "more_photos_positions.csv"
OUT_DIR = ROOT / "outputs" / "step3" / "own_boxes_new"
SHEETS_DIR = ROOT / "outputs" / "step3"
NEW_FOLDERS = ["5_kings_queens", "6_knights_pawns", "7_hiding", "8_dark_squares"]


def side_score(corners_a8_h8_h1_a1: np.ndarray, side_near_camera: str) -> float:
    """Higher = corners match side_near_camera better (larger y = lower in photo = nearer camera)."""
    a8, h8, h1, a1 = corners_a8_h8_h1_a1
    s = side_near_camera.lower()
    if "white near" in s:
        return float((a1[1] + h1[1]) - (a8[1] + h8[1]))
    if "black near" in s:
        return float((a8[1] + h8[1]) - (a1[1] + h1[1]))
    if "a1 corner" in s:
        return float(a1[1] - h8[1])
    if "h8 corner" in s:
        return float(h8[1] - a1[1])
    if "h1 corner" in s:
        return float(h1[1] - a8[1])
    if "a8 corner" in s:
        return float(a8[1] - h1[1])
    if "a-file" in s or "left side" in s:
        return float((a1[1] + a8[1]) - (h1[1] + h8[1]))
    if "h-file" in s or "right side" in s:
        return float((h1[1] + h8[1]) - (a1[1] + a8[1]))
    raise ValueError(f"Unknown side_near_camera: {side_near_camera}")


def match_score(boxes: np.ndarray, corners_a8_h8_h1_a1: np.ndarray, truth: dict) -> int:
    """How many true pieces Detector A matches at this orientation."""
    pred = boxes_to_squares(boxes, corners_a8_h8_h1_a1)
    return sum(1 for sq, piece in truth.items() if pred.get(sq) == piece)


def make_sheet(tiles: list[np.ndarray], cols: int = 4) -> np.ndarray:
    height = max(t.shape[0] for t in tiles)
    width = max(t.shape[1] for t in tiles)
    padded = [
        cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, width - t.shape[1],
                           cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for t in tiles
    ]
    padded += [np.full_like(padded[0], 255)] * (-len(padded) % cols)
    return np.vstack([np.hstack(padded[i:i + cols]) for i in range(0, len(padded), cols)])


def draw_corners_tile(photo: np.ndarray, corners_a8_h8_h1_a1: np.ndarray, label: str, ok: bool) -> np.ndarray:
    img = photo.copy()
    h, w = img.shape[:2]
    thick = max(3, w // 400)
    pts = corners_a8_h8_h1_a1.astype(np.int32)
    color = (0, 210, 0) if ok else (0, 140, 255)
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], True, color, thick)
    for pt, name in zip(pts, ["a8", "h8", "h1", "a1"]):
        c = (0, 0, 255) if name == "a1" else (0, 220, 0)
        cv2.circle(img, tuple(pt), max(10, w // 120), c, -1)
        cv2.putText(img, name, (int(pt[0]) + 12, int(pt[1]) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, w / 900, (255, 255, 255), thick + 4)
        cv2.putText(img, name, (int(pt[0]) + 12, int(pt[1]) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, w / 900, c, thick)
    tile = cv2.resize(img, (700, int(700 * h / w)))
    cv2.putText(tile, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3)
    cv2.putText(tile, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)
    return tile


def draw_boxes_tile(photo: np.ndarray, boxes: list, label: str) -> np.ndarray:
    img = photo.copy()
    h, w = img.shape[:2]
    thick = max(2, w // 600)
    for c, x0, y0, x1, y1 in boxes:
        color = (0, 200, 0) if c < 6 else (0, 0, 255)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), color, thick)
        cv2.putText(img, CLASSES[c], (int(x0), max(20, int(y0) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, w / 1500, color, thick)
    tile = cv2.resize(img, (700, int(700 * h / w)))
    cv2.putText(tile, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 3)
    cv2.putText(tile, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)
    return tile


def main():
    # 1. Load guide rows and match to the 24 photos in time order
    with open(GUIDE_CSV, newline="", encoding="utf-8") as f:
        guide_rows = list(csv.DictReader(f))
    by_folder: dict[str, list[dict]] = {fld: [] for fld in NEW_FOLDERS}
    for row in guide_rows:
        by_folder[row["folder"]].append(row)

    matched = []
    for fld in NEW_FOLDERS:
        files = sorted((DATA_DIR / fld).glob("*.jpg"), key=lambda p: (p.stat().st_mtime, p.name))
        assert len(files) == 6, f"Expected 6 photos in {fld}, found {len(files)}"
        assert len(by_folder[fld]) == 6, f"Expected 6 guide rows for {fld}"
        for path, row in zip(files, by_folder[fld]):
            matched.append((path, row))

    # Append new rows to labels.csv (idempotent: skip if already present)
    labels_path = DATA_DIR / "labels.csv"
    with open(labels_path, newline="", encoding="utf-8") as f:
        existing_rows = list(csv.DictReader(f))
        fieldnames = list(existing_rows[0].keys())
    existing_files = {r["file"] for r in existing_rows}
    next_no = max(int(r["photo_no"]) for r in existing_rows) + 1
    added = 0
    for path, row in matched:
        if path.name in existing_files:
            continue
        angle = row["angle"] + (f", {row['extra']}" if row["extra"] else "")
        existing_rows.append({
            "photo_no": str(next_no),
            "file": path.name,
            "folder": row["folder"],
            "setup": row["folder"],
            "side_near_camera": row["side_near_camera"],
            "angle": angle,
            "fen": row["fen"],
        })
        next_no += 1
        added += 1
    if added:
        with open(labels_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_rows)
    print(f"labels.csv: {added} rows added (total {len(existing_rows)})")

    # 2. Find corners (or reuse already-saved ones) + make piece boxes using labels.csv FENs
    fens_by_file = {r["file"]: r["fen"] for r in existing_rows}
    corners_path = DATA_DIR / "corners.json"
    corners_json = json.loads(corners_path.read_text(encoding="utf-8"))

    finder = CornerFinder()
    detector = YOLO(str(ROOT / "models" / "pieces_A.pt"))

    (OUT_DIR / "labels").mkdir(parents=True, exist_ok=True)
    boxes_result = {}
    corner_tiles, box_tiles = [], []
    report_rows = []
    warnings = []

    for idx, (path, row) in enumerate(matched, 1):
        photo = cv2.imread(str(path))
        h, w = photo.shape[:2]
        truth = fen_to_kinds(fens_by_file[path.name])

        if path.name in corners_json:
            corners = np.array(corners_json[path.name], dtype=np.float64)[::-1].copy()  # a8, h8, h1, a1
            method, conf, dark_strength = "saved", 1.0, 0.0
            r = detector.predict(photo, imgsz=1024, conf=0.1, verbose=False, device="cpu")[0]
            raw_boxes = np.column_stack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()])
            best_match = match_score(raw_boxes, corners, truth)
            other_match = match_score(raw_boxes, flip(corners), truth)
            agree = best_match >= other_match
        else:
            found = finder.find(photo)
            if found.corners is None:
                warnings.append(f"{path.name}: NO BOARD FOUND")
                continue

            c0, _, dark_strength = dark_square_rule(photo, found.corners)
            c1 = flip(c0)

            s0, s1 = side_score(c0, row["side_near_camera"]), side_score(c1, row["side_near_camera"])
            side_choice = 0 if s0 >= s1 else 1

            r = detector.predict(photo, imgsz=1024, conf=0.1, verbose=False, device="cpu")[0]
            raw_boxes = np.column_stack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()])
            m0, m1 = match_score(raw_boxes, c0, truth), match_score(raw_boxes, c1, truth)
            det_choice = 0 if m0 >= m1 else 1

            agree = (side_choice == det_choice)
            chosen_idx = det_choice if abs(m0 - m1) >= 3 else side_choice
            corners = c0 if chosen_idx == 0 else c1
            best_match = m0 if chosen_idx == 0 else m1
            other_match = m1 if chosen_idx == 0 else m0
            method, conf = found.method, found.confidence

            if not agree:
                warnings.append(
                    f"{path.name} ({row['folder']}): side_near_camera vs Detector A disagree "
                    f"(matches {best_match} vs {other_match} of {len(truth)})"
                )
            if method != "yolo" or conf < 0.5:
                warnings.append(f"{path.name}: method={method}, conf={conf:.2f}")

            corners_json[path.name] = np.round(corners[::-1], 1).tolist()

        # 3. Make automatic piece boxes
        board = flatten_board(photo, corners)
        camera = board_camera(board.flat_to_photo, photo.shape)
        boxes = []
        for square, letter in truth.items():
            x0, y0, x1, y1 = np.clip(piece_box(camera, square, letter), 0, [w, h, w, h])
            boxes.append([CLASSES.index(letter), *np.round([x0, y0, x1, y1], 1).tolist()])
        boxes_result[path.name] = boxes

        yolo_lines = [
            f"{c} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
            for c, x0, y0, x1, y1 in boxes
        ]
        (OUT_DIR / "labels" / (path.stem + ".txt")).write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

        tag = f"#{idx} {row['folder']} | {path.stem[-6:]} | {best_match}/{len(truth)}"
        corner_tiles.append(draw_corners_tile(photo, corners, tag, agree and conf >= 0.5))
        box_tiles.append(draw_boxes_tile(photo, boxes, tag))
        report_rows.append({
            "idx": idx, "file": path.name, "folder": row["folder"],
            "side": row["side_near_camera"], "method": method,
            "conf": round(conf, 3), "dark": round(dark_strength, 1),
            "match": f"{best_match}/{len(truth)} (flip: {other_match})",
            "agree": agree, "boxes": len(boxes),
        })
        print(
            f"[{idx:02d}/24] {path.name} ({row['folder']}): {method} conf={conf:.2f} "
            f"match={best_match}/{len(truth)} (flip {other_match}) agree={agree} boxes={len(boxes)}",
            flush=True,
        )

    corners_path.write_text(json.dumps(corners_json, indent=1), encoding="utf-8")
    (OUT_DIR / "own_boxes.json").write_text(json.dumps(boxes_result, indent=1), encoding="utf-8")

    corners_sheet = SHEETS_DIR / "3k2_corners_sheet.jpg"
    boxes_sheet = SHEETS_DIR / "3k2_boxes_sheet.jpg"
    cv2.imwrite(str(corners_sheet), make_sheet(corner_tiles, cols=4), [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(str(boxes_sheet), make_sheet(box_tiles, cols=4), [cv2.IMWRITE_JPEG_QUALITY, 85])

    total_boxes = sum(len(b) for b in boxes_result.values())
    print(f"\nDONE: {len(boxes_result)}/24 photos labeled, {total_boxes} piece boxes.")
    print(f"Sheets saved: {corners_sheet} and {boxes_sheet}")
    if warnings:
        print("\nWARNINGS:")
        for w_msg in warnings:
            print("  -", w_msg)
    else:
        print("\nNo warnings! Every photo found cleanly and agreed on a1.")

    # Write a clean HTML review page for easy browser viewing
    rows_html = "\n".join(
        f"<tr><td>{r['idx']}</td><td>{r['folder']}</td><td><code>{r['file']}</code></td>"
        f"<td>{r['side']}</td><td>{r['method']} ({r['conf']})</td><td>{r['match']}</td>"
        f"<td>{'OK' if r['agree'] else 'CHECK'}</td><td>{r['boxes']}</td></tr>"
        for r in report_rows
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>3k2: 24 New Photos — Corners &amp; Piece Boxes</title>
<style>
  body {{ font-family: Inter, system-ui, sans-serif; margin: 24px; background: #111316; color: #e9ecee; }}
  h1, h2 {{ margin: 0 0 12px; }}
  p {{ color: #b0b8c0; }}
  img {{ max-width: 100%; border-radius: 6px; border: 1px solid #2b3036; margin-bottom: 28px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0 28px; font-size: 14px; }}
  th, td {{ border-bottom: 1px solid #262a2e; padding: 8px 10px; text-align: left; }}
  th {{ color: #9aa0a6; }}
  code {{ color: #8be9fd; }}
</style>
</head>
<body>
  <h1>3k2 — 24 New Photos Check Sheet</h1>
  <p>{len(boxes_result)}/24 photos labeled, {total_boxes} piece boxes generated. Red dot = <b>a1</b>; green boxes = white pieces, red boxes = black pieces.</p>
  <h2>1. Piece boxes (check that boxes sit nicely on each piece)</h2>
  <img src="3k2_boxes_sheet.jpg" alt="Piece boxes sheet">
  <h2>2. Board corners &amp; a1</h2>
  <img src="3k2_corners_sheet.jpg" alt="Corners sheet">
  <h2>3. Per-photo numbers</h2>
  <table>
    <thead><tr><th>#</th><th>Folder</th><th>File</th><th>Camera side</th><th>Corners</th><th>Detector A match</th><th>a1 check</th><th>Boxes</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
</body>
</html>
"""
    (SHEETS_DIR / "3k2_review.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
