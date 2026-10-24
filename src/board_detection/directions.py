"""Stage 4: split lines into the board's two directions (rows and columns), at any angle.

Chesscog throws away lines more than 30 deg from horizontal/vertical, so it fails on turned boards.
Here the two directions are found by clustering, whatever angle the board has.
"""
import cv2
import numpy as np

from src.board_detection.geometry import intersect
from src.board_detection.settings import Settings


def split_directions(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Cluster lines into two directions with 2-means on the doubled angle.

    A line at angle theta is the same line at theta + 180 deg; doubling the angle makes those equal,
    so lines just below and just above 180 deg land next to each other instead of on opposite ends.
    """
    if len(lines) < 4:
        return None
    doubled = np.stack([np.cos(2 * lines[:, 1]), np.sin(2 * lines[:, 1])], axis=1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    _, labels, centers = cv2.kmeans(doubled, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    # Angle between the two directions. In doubled-angle space perpendicular lines point opposite ways
    # (180 deg apart), so halve the angle between the two cluster centres.
    cosine = centers[0] @ centers[1] / (np.linalg.norm(centers[0]) * np.linalg.norm(centers[1]))
    angle_between = np.degrees(np.arccos(np.clip(cosine, -1, 1))) / 2
    if angle_between < 20 or min((labels == 0).sum(), (labels == 1).sum()) < 2:
        return None   # no two clearly different directions -> no grid here
    return lines[labels == 0], lines[labels == 1]


def merge_and_sort(lines: np.ndarray, other: np.ndarray, center: np.ndarray, s: Settings) -> np.ndarray:
    """Merge near-duplicate lines and sort them in order across the board.

    Each line is placed by where it crosses a reference line through the image centre that runs in the
    other direction. Lines whose crossings are closer than merge_px are one line; the strongest is kept.
    """
    theta = np.median(other[:, 1])
    ref = np.array([[center @ np.array([np.cos(theta), np.sin(theta)]), theta]])
    points = intersect(lines, ref)[:, 0]
    direction = np.array([-np.sin(theta), np.cos(theta)])
    position = (points - center) @ direction
    order = np.argsort(position)
    kept, last = [], None
    for i in order:   # walk along the reference line; start a new group when the gap is big enough
        if last is None or position[i] - position[last] > s.merge_px:
            kept.append(i)
        elif i < kept[-1]:   # same group: lower index = more Hough votes = keep that one
            kept[-1] = i
        last = i
    return lines[kept]
