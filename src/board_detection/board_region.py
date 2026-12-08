"""Version v7, before stage 3: find the rough area of the board, so lines outside it are ignored.

A chessboard is full of X-shaped corners: four squares meet, dark-light-dark-light. Image people call
these "saddle points". Wood grain, a table edge or a wall gives long straight edges but almost no
X-corners. So: find the X-corners, keep the biggest dense cluster of them, and draw a generous outline
around it. Edges outside that outline (wood grain, the table's edge) are thrown away before Hough.
"""
import cv2
import numpy as np

from src.board_detection.settings import Settings


def saddle_points(gray: np.ndarray, s: Settings) -> np.ndarray:
    """X-corner positions (x, y), as an (N, 2) array.

    The second derivatives say how brightness curves. At an X-corner it curves up in one direction
    and down in the other, so Ixy^2 - Ixx * Iyy is large and positive. Along a straight edge or on
    smooth wood it stays near zero.
    """
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), s.saddle_sigma)
    ixx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0)
    iyy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2)
    ixy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1)
    strength = np.maximum(0, ixy * ixy - ixx * iyy)
    is_peak = strength == cv2.dilate(strength, np.ones((9, 9), np.uint8))   # strongest in its 9 x 9 area
    strong = strength > s.saddle_min * np.percentile(strength, 99.9)
    ys, xs = np.nonzero(is_peak & strong)
    return np.stack([xs, ys], axis=1)


def board_region_mask(points: np.ndarray, shape: tuple[int, int], s: Settings) -> np.ndarray | None:
    """White (255) where the board probably is, black elsewhere. None if no cluster of X-corners was found.

    `points` are the X-corners from saddle_points, `shape` is the photo's (height, width).

    1. Put a disc on every X-corner; discs of neighbouring corners touch and form blobs.
    2. Keep the blob holding the most X-corners: that is the board (pieces add more, which is fine).
    3. Take its convex outline and grow it a little, so the board's outer edge lines stay inside.
    """
    if len(points) < 10:
        return None
    radius = round(s.region_join * max(shape))
    discs = np.zeros(shape, np.uint8)
    for x, y in points:
        cv2.circle(discs, (int(x), int(y)), radius, 255, -1)
    n_blobs, blob_of = cv2.connectedComponents(discs)
    if n_blobs < 2:
        return None
    pixel = np.clip(np.round(points).astype(int), 0, np.array(shape[::-1]) - 1)
    blob_of_point = blob_of[pixel[:, 1], pixel[:, 0]]
    corners_per_blob = np.bincount(blob_of_point, minlength=n_blobs)
    corners_per_blob[0] = 0                       # label 0 is the background
    board_points = pixel[blob_of_point == corners_per_blob.argmax()]

    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(board_points.astype(np.int32)), 255)
    grow = round(s.region_grow * max(shape))
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
