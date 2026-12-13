"""Step 3b: cut the tall square pictures that the classifier (B1 upright, B2 column) learns from.

Every picture is 100 x 200 (step 2d) and goes into a folder named after what stands on the
square: empty, white_pawn, ..., black_king. (Full names, not FEN letters, because Windows
folder names ignore case, so "P" and "p" would land in the same folder.)

Sources
    train  ChessReD2K train (true corners, 1 copy, corners shaken a little like the corner
           finder's error), renders test.zip (2 copies), your 16 practice photos (10 copies),
           Roboflow pieces (made in the cloud by `roboflow` below: only boxed pieces, never its
           empty squares, because some Roboflow pieces have no box)
    val    ChessReD2K val, renders val.zip, your 4 check photos: true corners, 1 copy, every square

Empty squares: in train we keep as many empties as pieces per photo (at least 8), picked at
random, so "empty" doesn't swamp the rest. Val keeps every square, like the real app.

    python -m src.pieces.make_crop_sets laptop OUT        # ChessReD + renders + your photos
    python -m src.pieces.make_crop_sets roboflow ZIP BOARDS_JSON OUT   # Roboflow pieces (cloud)
"""
import csv
import json
import os
import random
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from src.board_squares.crops import METHODS, tall_crops
from src.board_squares.datasets import CHESSRED_LETTERS, OWN_PHOTOS, OWN_SPLIT, order_clockwise, piece_hits
from src.board_squares.flatten import flatten_board
from src.dataset.chessred import ROOT, image_rows, load_annotations, photo_ids, read_photo, true_corners

NAMES = {"P": "white_pawn", "N": "white_knight", "B": "white_bishop", "R": "white_rook", "Q": "white_queen",
         "K": "white_king", "p": "black_pawn", "n": "black_knight", "b": "black_bishop", "r": "black_rook",
         "q": "black_queen", "k": "black_king", None: "empty"}
CHECK_PHOTOS = {"IMG_20261206_200240.jpg", "IMG_20261206_200510.jpg",
                "IMG_20261206_202802.jpg", "IMG_20261206_203246.jpg"}   # same 4 as the step 1 retrain
SHAKE = 0.003          # corner shake: standard deviation as a share of the photo's longer side (~3 px at 1024)
MIN_EMPTIES = 8
JPEG = [cv2.IMWRITE_JPEG_QUALITY, 90]
rng = random.Random(3)
nprng = np.random.default_rng(3)
SKIP: set[str] = set()   # photo names already cut (from OUT/done.txt), so a stopped run can carry on


def fen_to_kinds(fen: str) -> dict[str, str]:
    """'rnbqkbnr/pppppppp/8/...' -> {'a8': 'r', 'b8': 'n', ...} (pieces only)."""
    kinds = {}
    for row, line in enumerate(fen.split()[0].split("/")):
        col = 0
        for ch in line:
            if ch.isdigit():
                col += int(ch)
            else:
                kinds["abcdefgh"[col] + str(8 - row)] = ch
                col += 1
    return kinds


# ---------- sources: each yields (name, photo, corners a8,h8,h1,a1, {square: FEN letter}) ----------

def chessred(split: str):
    rows, corners_by_id = image_rows(), true_corners(split)
    kinds_by_id: dict[int, dict] = {}
    for p in load_annotations()["annotations"]["pieces"]:
        kinds_by_id.setdefault(p["image_id"], {})[p["chessboard_position"]] = CHESSRED_LETTERS[p["category_id"]]
    for photo_id in photo_ids(split):
        if Path(rows[photo_id]["file_name"]).stem in SKIP:
            continue
        photo = read_photo(photo_id)
        if photo is not None:
            yield Path(rows[photo_id]["file_name"]).stem, photo, corners_by_id[photo_id], kinds_by_id.get(photo_id, {})


def renders(zip_name: str):
    """Like datasets.renders_val, for any renders zip: pick a8 by putting the most pieces on their squares."""
    with zipfile.ZipFile(ROOT / "data" / "chesscog_renders" / zip_name) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".json")):
            if Path(name).stem in SKIP:
                continue
            label = json.loads(archive.read(name))
            photo = cv2.imdecode(np.frombuffer(archive.read(name[:-5] + ".png"), np.uint8), cv2.IMREAD_COLOR)
            pieces = [(p["square"], p["box"]) for p in label["pieces"]]
            clockwise = order_clockwise(np.array(label["corners"], dtype=np.float64))
            options = [np.roll(clockwise, -k, axis=0) for k in range(4)]
            best = int(np.argmax([piece_hits(flatten_board(photo, c), pieces) for c in options]))
            yield Path(name).stem, photo, options[best], {p["square"]: p["piece"] for p in label["pieces"]}


def own(names: list[str], folder: Path = Path(os.environ.get("OWN_PHOTOS", OWN_PHOTOS))):   # env: Linux VM mount
    clicked = json.loads((folder / "corners.json").read_text())
    with open(folder / "labels.csv", newline="", encoding="utf-8") as f:
        fens = {row["file"]: row["fen"] for row in csv.DictReader(f)}
    for name in names:
        if Path(name).stem in SKIP:
            continue
        photo = cv2.imread(str(next(folder.glob(f"*/{name}"))))
        corners = np.array(clicked[name], dtype=np.float64)[::-1].copy()    # a1,h1,h8,a8 -> a8,h8,h1,a1
        yield Path(name).stem, photo, corners, fen_to_kinds(fens[name])


# ---------- cutting ----------

def shaken(corners: np.ndarray, photo: np.ndarray) -> np.ndarray:
    return corners + nprng.normal(0, SHAKE * max(photo.shape[:2]), corners.shape)


def save(out: Path, split: str, method: str, kind: str | None, file_name: str, crop: np.ndarray):
    folder = out / method / split / NAMES[kind]
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / file_name), crop, JPEG)


def cut_source(out: Path, split: str, source, tag: str, copies: int = 1, shake: bool = True,
               all_empties: bool = False, pieces_only: bool = False) -> int:
    count = 0
    done_file = out / "done.txt"          # lets a stopped run carry on where it stopped
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    for n_photos, (name, photo, corners, kinds) in enumerate(source, 1):
        if f"{split}/{tag}/{name}" in done:
            continue
        for copy in range(copies):
            used = shaken(corners, photo) if shake else corners
            board = flatten_board(photo, used)
            squares = list(kinds)
            if not pieces_only:
                empties = [s for s in (f + r for f in "abcdefgh" for r in "12345678") if s not in kinds]
                if not all_empties:
                    empties = rng.sample(empties, min(len(empties), max(len(kinds), MIN_EMPTIES)))
                squares += empties
            for method in METHODS:
                crops = tall_crops(photo, board, method)
                for square in squares:
                    save(out, split, method, kinds.get(square), f"{tag}_{name}_{square}_{copy}.jpg", crops[square])
            count += len(squares)
        with open(done_file, "a") as f:
            f.write(f"{split}/{tag}/{name}\n")
        if n_photos % 100 == 0:
            print(f"  {tag} {split}: {n_photos} photos, {count} pictures", flush=True)
    print(f"{tag} {split}: {count} pictures per method", flush=True)
    return count


def laptop(out_folder: str):
    out = Path(out_folder)
    if (out / "done.txt").exists():
        SKIP.update(line.rsplit("/", 1)[1] for line in (out / "done.txt").read_text().split())
    practice = json.loads(OWN_SPLIT.read_text())["practice"]
    cut_source(out, "val", own(sorted(CHECK_PHOTOS)), "own", shake=False, all_empties=True)
    cut_source(out, "train", own([n for n in practice if n not in CHECK_PHOTOS]), "own", copies=10)
    cut_source(out, "val", renders("val.zip"), "renders", shake=False, all_empties=True)
    cut_source(out, "train", renders("test.zip"), "renders", copies=2)
    cut_source(out, "val", chessred("val"), "chessred", shake=False, all_empties=True)
    cut_source(out, "train", chessred("train"), "chessred")


def roboflow(zip_path: str, boards_json: str, out_folder: str):
    """Only clean photos from Roboflow train + valid, only squares that have a box, 3 shaken copies."""
    boards = json.loads(Path(boards_json).read_text())

    def source():
        with zipfile.ZipFile(zip_path) as archive:
            for name in sorted(n for n in archive.namelist() if "/images/" in n and n.endswith(".jpg")):
                info = boards.get(Path(name).name)
                if info and info["clean"] and info["split"] in ("train", "valid"):
                    photo = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
                    yield Path(name).stem[:12], photo, np.array(info["corners"]), info["squares"]

    cut_source(Path(out_folder), "train", source(), "roboflow", copies=3, pieces_only=True)


def check_sheet(out_folder: str, method: str = "upright", per_class: int = 12):
    """One row per answer folder: random training pictures, to check the labels by eye."""
    root = Path(out_folder) / method / "train"
    rows = []
    for kind in NAMES.values():
        files = sorted((root / kind).glob("*.jpg"))
        picks = [cv2.imread(str(f)) for f in rng.sample(files, min(per_class, len(files)))]
        picks += [np.full((200, 100, 3), 255, np.uint8)] * (per_class - len(picks))
        label = np.full((200, 160, 3), 255, np.uint8)
        cv2.putText(label, kind.replace("_", " "), (4, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.putText(label, f"{len(files)}", (4, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)
        rows.append(np.hstack([label] + picks))
    cv2.imwrite(str(Path(out_folder) / f"3b_check_sheet_{method}.jpg"), np.vstack(rows), JPEG)


if __name__ == "__main__":
    if sys.argv[1] == "laptop":
        laptop(sys.argv[2])
    elif sys.argv[1] == "roboflow":
        roboflow(*sys.argv[2:5])
    elif sys.argv[1] == "sheet":
        for m in METHODS:
            check_sheet(sys.argv[2], m)
