"""Stage 3: find straight lines with the Hough transform, and remove near-duplicates."""
import cv2
import numpy as np

from src.board_detection.settings import Settings


def find_lines(edges: np.ndarray, s: Settings) -> np.ndarray:
    """Hough lines as rows of (rho, theta), strongest first."""
    lines = cv2.HoughLines(edges, 1, np.pi / 360, s.hough_votes)
    if lines is None:
        return np.zeros((0, 2))
    lines = lines[:, 0, :]
    # One strong edge gives many almost identical lines. Drop those first (keep the strongest of each),
    # otherwise they fill the max_lines limit and the fainter grid lines get cut.
    kept = []
    for rho, theta in lines:
        if all(not same_line(rho, theta, r, t, s.merge_px) for r, t in kept):
            kept.append((rho, theta))
            if len(kept) == s.max_lines:
                break
    return np.array(kept)


def same_line(r1: float, t1: float, r2: float, t2: float, merge_px: float) -> bool:
    """True if two (rho, theta) lines are nearly the same line (also across the 0/180 deg wrap)."""
    if abs(t1 - t2) > np.pi / 2:   # theta near 0 and near 180 deg: same direction, flipped rho
        t2, r2 = t2 - np.pi if t2 > t1 else t2 + np.pi, -r2
    return abs(r1 - r2) < merge_px and abs(t1 - t2) < np.radians(2)
