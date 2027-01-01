"""Find the board's 4 corners: YOLO first, the classical finder as a backup (decided Dec 8).

    from src.board_finder import CornerFinder
    finder = CornerFinder()                      # loads models/board_corners.pt once
    result = finder.find(cv2.imread("photo.jpg"))
    result.corners    # 4 x 2 corners in the photo's own pixels, clockwise on screen, or None
    result.method     # "yolo", "classical", or None (both gave up)

Why a backup: YOLO is fast (well under 0.1 s) and scored 100% on the 12 test photos, but when it
can't see all 4 corners (or isn't sure about one) the classical finder (v7 + precision step,
about 1.8 s) gets a turn. Which corner is a1 is not decided here; that is step 2.

Both finders work on a copy shrunk so its longer side is 1024 px (what both were made for),
and the corners are scaled back to the full-size photo.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.board_detection.pipeline import run_pipeline
from src.board_detection.settings import Settings
from src.model_hub import get_model_path

WORK_SIZE = 1024
MIN_CONFIDENCE = 0.25      # if YOLO's weakest corner is less sure than this, ask the classical finder too
MIN_GAP = 0.03             # two YOLO corners closer than 3% of the photo size are the same corner found twice


@dataclass
class FoundBoard:
    corners: np.ndarray | None    # 4 x 2, full-size pixels, clockwise on screen
    method: str | None            # "yolo", "classical" or None
    confidence: float             # YOLO's weakest-corner confidence (0 if YOLO gave up)
    seconds: float


def order_clockwise(points: np.ndarray) -> np.ndarray:
    """Sort 4 points by their angle around their centre, so they go once around the board."""
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    return points[np.argsort(angles)]


def is_convex(quad: np.ndarray) -> bool:
    """True if the 4 points (in order) make a proper four-sided shape, not a bow tie."""
    signs = []
    for i in range(4):
        a, b = quad[(i + 1) % 4] - quad[i], quad[(i + 2) % 4] - quad[(i + 1) % 4]
        signs.append(a[0] * b[1] - a[1] * b[0])
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


class CornerFinder:
    """Load the YOLO model once, then call find(photo) for each photo."""

    def __init__(self, weights: Path | None = None, use_backup: bool = True, min_confidence: float = MIN_CONFIDENCE):
        from ultralytics import YOLO     # imported here so the classical code works without ultralytics
        weights_path = weights if weights is not None else get_model_path("board_corners.pt")
        self.model = YOLO(str(weights_path))
        self.use_backup = use_backup
        self.min_confidence = min_confidence
        self.classical_settings = Settings(version="v7")

    def yolo(self, small: np.ndarray) -> tuple[np.ndarray | None, float]:
        """YOLO on the 1024-px copy: (4 clockwise corners or None, weakest corner's confidence)."""
        result = self.model.predict(small, imgsz=WORK_SIZE, conf=0.05, max_det=20, verbose=False, device="cpu")[0]
        if result.keypoints is None or len(result.boxes) < 4:
            return None, 0.0
        points = result.keypoints.xy[:, 0, :].cpu().numpy()
        confidence = result.boxes.conf.cpu().numpy()
        min_gap = MIN_GAP * max(small.shape[:2])
        kept, kept_conf = [], []
        for i in np.argsort(-confidence):
            if all(np.linalg.norm(points[i] - k) > min_gap for k in kept):
                kept.append(points[i])
                kept_conf.append(confidence[i])
            if len(kept) == 4:
                quad = order_clockwise(np.array(kept))
                return (quad if is_convex(quad) else None), float(min(kept_conf))
        return None, 0.0

    def find(self, photo: np.ndarray) -> FoundBoard:
        """photo: a BGR array (cv2.imread turns phone photos upright using the EXIF tag)."""
        start = time.perf_counter()
        scale = WORK_SIZE / max(photo.shape[:2])
        small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else photo
        scale = min(scale, 1.0)

        corners, confidence = self.yolo(small)
        if corners is not None and (confidence >= self.min_confidence or not self.use_backup):
            return FoundBoard(corners / scale, "yolo", confidence, time.perf_counter() - start)
        if self.use_backup:
            classical = run_pipeline(small, self.classical_settings).corners
            if classical is not None:
                quad = order_clockwise(classical)
                if is_convex(quad):
                    return FoundBoard(quad / scale, "classical", confidence, time.perf_counter() - start)
        if corners is not None:          # YOLO was unsure and classical gave up: YOLO's guess beats nothing
            return FoundBoard(corners / scale, "yolo", confidence, time.perf_counter() - start)
        return FoundBoard(None, None, 0.0, time.perf_counter() - start)
