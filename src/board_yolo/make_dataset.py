"""Write YOLO-pose labels for the ChessReD2K photos (no images are copied).

    python -m src.board_yolo.make_dataset

Each board corner is its own object of one class, "corner": a small box around it plus one exact point.
The model doesn't have to know which corner is a1 (that can't be told reliably from the picture, and a
first try with named corners made the model put all four in the middle of the board). Which corner is a1
is worked out later, in step 2.

One label line per corner:  0  box_x box_y box_w box_h  point_x point_y 2
All numbers are fractions of the image size (0..1); "2" means "visible".
YOLO finds a photo's label file by replacing /images/ with /labels/ in its path, so the labels go to
data/chessred/labels/<game>/<photo>.txt, next to data/chessred/images/<game>/<photo>.jpg.

Also writes data/yolo_board/{train,val,test}.txt (lists of photo paths) and board.yaml.
"""
import numpy as np

from src.dataset.chessred import DATA, IMG_SIZE, ROOT, image_rows, photo_ids, true_corners

OUT = ROOT / "data" / "yolo_board"


def label_lines(corners: np.ndarray) -> list[str]:
    """corners: 4 x 2 array in 1024-px coordinates -> 4 YOLO-pose label lines, one per corner.

    The box around each corner is one square wide (the board's average side / 8), so it includes
    the corner's surroundings: the last squares, the border and the frame line.
    """
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    box = sides.mean() / 8 / IMG_SIZE
    lines = []
    for x, y in corners / IMG_SIZE:
        x0, x1 = max(x - box / 2, 0), min(x + box / 2, 1)
        y0, y1 = max(y - box / 2, 0), min(y + box / 2, 1)
        values = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, min(max(x, 0), 1), min(max(y, 0), 1), 2]
        lines.append("0 " + " ".join(f"{v:.6f}" for v in values))
    return lines


def main() -> None:
    images = image_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    for cache in (DATA / "labels").glob("*.cache"):   # YOLO's label caches from the old format
        cache.unlink()
    for split in ("train", "val", "test"):
        corners = true_corners(split)
        paths = []
        for photo_id in photo_ids(split):
            image_path = DATA / images[photo_id]["path"]
            label_path = DATA / "labels" / image_path.parent.name / (image_path.stem + ".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(label_lines(corners[photo_id])) + "\n")
            paths.append(image_path.as_posix())
        (OUT / f"{split}.txt").write_text("\n".join(paths) + "\n")
        print(f"{split}: {len(paths)} photos, {4 * len(paths)} corners")

    # kpt_shape [1, 3]: one point per object (x, y, visible). flip_idx [0]: mirroring keeps it point 0.
    (OUT / "board.yaml").write_text(
        f"path: {OUT.as_posix()}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        "test: test.txt\n"
        "kpt_shape: [1, 3]\n"
        "flip_idx: [0]\n"
        "names:\n"
        "  0: corner\n"
    )
    print("saved", OUT / "board.yaml")


if __name__ == "__main__":
    main()
