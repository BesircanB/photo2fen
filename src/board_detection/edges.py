"""Stage 2: find edges with Canny, using thresholds taken from this photo's own gradients."""
import cv2
import numpy as np

from src.board_detection.settings import Settings


def find_edges(gray: np.ndarray, s: Settings) -> np.ndarray:
    """High threshold = a high percentile of the photo's gradient strengths, low threshold = half of it.

    Chesscog uses the same fixed thresholds for every photo; this adapts to dark and bright photos.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    strength = np.abs(gx) + np.abs(gy)          # Canny's default (L1) gradient measure
    high = float(np.percentile(strength, s.edge_percentile))
    return cv2.Canny(gray, 0.5 * high, high)
