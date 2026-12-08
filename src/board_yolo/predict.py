"""Find the board's 4 corners with the trained YOLO-pose model (it finds 4 "corner" objects).

    python -m src.board_yolo.predict --split val

Saves outputs/board_yolo/<split>_corners.json in the format src.evaluation.evaluate_corners reads,
so YOLO-pose and the classical detector are scored exactly the same way.
"""
import argparse
import json
import time

import numpy as np
from ultralytics import YOLO

from src.dataset.chessred import DATA, ROOT, image_rows, photo_ids

OUT = ROOT / "outputs" / "board_yolo"
DEFAULT_WEIGHTS = OUT / "train" / "weights" / "best.pt"


class BoardFinder:
    """Load the model once, then call find(image) for each photo."""

    def __init__(self, weights=DEFAULT_WEIGHTS, imgsz: int = 1024):
        self.model = YOLO(str(weights))
        self.imgsz = imgsz

    def find(self, image) -> tuple[np.ndarray | None, float]:
        """image: a file path or a BGR array.

        Returns (4 x 2 corners in pixels, going clockwise around the board, confidence) or (None, 0.0)
        if fewer than 4 corners were found. Which corner is a1 is not known here; that's step 2.
        Confidence = the lowest of the 4 corners' confidences (the board is only as sure as its weakest corner).
        """
        result = self.model.predict(image, imgsz=self.imgsz, verbose=False)[0]
        if result.keypoints is None or len(result.boxes) < 4:
            return None, 0.0
        top4 = result.boxes.conf.argsort(descending=True)[:4].cpu().numpy()
        points = result.keypoints.xy[top4, 0].cpu().numpy()
        return order_clockwise(points), float(result.boxes.conf[top4].min())


def order_clockwise(points: np.ndarray) -> np.ndarray:
    """Sort 4 points by their angle around their centre, so they go once around the board (clockwise on screen)."""
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    return points[np.argsort(angles)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Find board corners with YOLO-pose.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    args = parser.parse_args()

    finder = BoardFinder(args.weights)
    images = image_rows()
    predictions, confidences, seconds = {}, {}, []
    for photo_id in photo_ids(args.split):
        start = time.perf_counter()
        corners, confidence = finder.find(str(DATA / images[photo_id]["path"]))
        seconds.append(time.perf_counter() - start)
        predictions[str(photo_id)] = None if corners is None else corners.tolist()
        confidences[str(photo_id)] = confidence

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{args.split}_corners.json", "w") as f:
        json.dump(predictions, f)
    with open(OUT / f"{args.split}_confidence.json", "w") as f:
        json.dump(confidences, f)
    found = sum(v is not None for v in predictions.values())
    print(f"{args.split}: board found in {found}/{len(predictions)} photos, "
          f"{1000 * np.median(seconds):.0f} ms per photo (including reading the file)")
    print("saved", OUT / f"{args.split}_corners.json")


if __name__ == "__main__":
    main()
