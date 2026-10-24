"""Stages 1-2: clean up the photo, then find edges.

1. Clean up: grayscale -> CLAHE (even out lighting) -> Gaussian blur (remove fine texture like wood grain).
2. Edges: Canny, with thresholds taken from this photo's own gradients.
"""
import cv2
import numpy as np

from src.board_detection.settings import Settings


def clean_up(img: np.ndarray, s: Settings) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=s.clahe_clip, tileGridSize=(8, 8)).apply(gray)
    return cv2.GaussianBlur(gray, (s.blur, s.blur), 0)


def find_edges(gray: np.ndarray, s: Settings) -> np.ndarray:
    """High threshold = a high percentile of the photo's gradient strengths, low threshold = half of it.

    Chesscog uses the same fixed thresholds for every photo; this adapts to dark and bright photos.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    strength = np.abs(gx) + np.abs(gy)          # Canny's default (L1) gradient measure
    high = float(np.percentile(strength, s.edge_percentile))
    return cv2.Canny(gray, 0.5 * high, high)
