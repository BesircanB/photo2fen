"""Step 3h: race the piece methods through the full app chain, on CPU.

For every check photo:
    corner finder (step 1) -> dark-square rule (step 2) -> 64 named squares -> pieces
    A   piece detector on the whole photo; each box's "foot" -> its square
    B1  square classifier on the 64 upright tall crops
Which corner is a1 is step 3l, so here each photo is scored after "flip if needed" (like step 2).

The detector's raw boxes (and the classifier's answers) are saved, so different foot rules can be
compared afterwards without running the models again.

    python -m src.pieces.race OUT_FOLDER
"""
import csv
import json
import pickle
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.board_finder import CornerFinder
from src.board_squares.crops import tall_crops
from src.board_squares.datasets import CHESSRED_LETTERS, renders_val
from src.board_squares.flatten import flatten_board
from src.board_squares.orientation import dark_square_rule
from src.board_squares.squares import SQUARES
from src.pieces.make_crop_sets import CHECK_PHOTOS, fen_to_kinds

ROOT = Path(__file__).resolve().parents[2]
CLASSES = "PNBRQKpnbrqk"          # detector class ids
CLS_LETTER = {"empty": None, "white_pawn": "P", "white_knight": "N", "white_bishop": "B", "white_rook": "R",
              "white_queen": "Q", "white_king": "K", "black_pawn": "p", "black_knight": "n", "black_bishop": "b",
              "black_rook": "r", "black_queen": "q", "black_king": "k"}


def chessred_val(zip_path: Path, annotations_path: Path):
    a = json.loads(annotations_path.read_text())
    images = {i["id"]: i for i in a["images"]}
    kinds = {}
    for p in a["annotations"]["pieces"]:
        kinds.setdefault(p["image_id"], {})[p["chessboard_position"]] = CHESSRED_LETTERS[p["category_id"]]
    with zipfile.ZipFile(zip_path) as z:
        for i in a["splits"]["chessred2k"]["val"]["image_ids"]:
            photo = cv2.imdecode(np.frombuffer(z.read(images[i]["path"]), np.uint8), cv2.IMREAD_COLOR)
            yield images[i]["file_name"], photo, kinds.get(i, {})


def own_check(folder: Path, names=sorted(CHECK_PHOTOS)):
    with open(folder / "labels.csv", newline="", encoding="utf-8") as f:
        fens = {r["file"]: r["fen"] for r in csv.DictReader(f)}
    for name in names:
        yield name, cv2.imread(str(next(folder.glob(f"*/{name}")))), fen_to_kinds(fens[name])


def run(groups, out: Path):
    finder = CornerFinder()
    detector = YOLO(str(ROOT / "models" / "pieces_A.pt"))
    classifier = YOLO(str(ROOT / "models" / "pieces_B1.pt"))
    records = []
    t_start = time.perf_counter()
    for group, source in groups:
        for n, (name, photo, kinds) in enumerate(source, 1):
            rec = {"group": group, "name": name, "kinds": kinds}
            t = time.perf_counter()
            found = finder.find(photo)
            rec["t_corners"] = time.perf_counter() - t
            if found.corners is not None:
                corners, board, _ = dark_square_rule(photo, found.corners)
                rec["corners"] = corners
                t = time.perf_counter()
                r = detector.predict(photo, imgsz=1024, conf=0.1, verbose=False, device="cpu")[0]
                rec["t_A"] = time.perf_counter() - t
                rec["boxes"] = np.column_stack([r.boxes.xyxy.numpy(), r.boxes.conf.numpy(), r.boxes.cls.numpy()])
                t = time.perf_counter()
                crops = tall_crops(photo, board, "upright")
                results = classifier.predict([crops[s] for s in SQUARES], imgsz=224, verbose=False, device="cpu")
                rec["t_B1"] = time.perf_counter() - t
                rec["B1"] = {s: CLS_LETTER[classifier.names[res.probs.top1]] for s, res in zip(SQUARES, results)}
                rec["B1_conf"] = {s: float(res.probs.top1conf) for s, res in zip(SQUARES, results)}
            records.append(rec)
            if n % 10 == 0 or group.startswith("Your"):
                print(f"{group}: {n} photos ({time.perf_counter() - t_start:.0f} s so far)", flush=True)
        print(f"{group}: done", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "race_records.pkl", "wb") as f:
        pickle.dump(records, f)
    return records


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    pf = Path("/mnt/project-files/photo2fen")
    if pf.exists():   # cloud
        photos = Path("/mnt/user-data/uploads/chess-board-mydata")
        val_zip, annotations = pf / "step3_results/chessred_val.zip", pf / "data/chessred/annotations.json"
    else:             # Besir's laptop
        photos = Path.home() / "Desktop" / "chess-board-mydata"
        val_zip, annotations = ROOT / "outputs/step3/chessred_val.zip", ROOT / "data/chessred/annotations.json"
    groups = [
        ("Your 4 check photos", own_check(photos)),
        ("Renders val", ((e.name, e.photo, e.kinds) for e in renders_val())),
        ("ChessReD val", chessred_val(val_zip, annotations)),
    ]
    run(groups, out)
