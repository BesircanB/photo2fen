"""Stage 1: clean up the photo. Grayscale -> CLAHE (even out lighting) -> Gaussian blur (remove fine texture)."""
import cv2
import numpy as np

from src.board_detection.settings import Settings


def clean_up(img: np.ndarray, s: Settings) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=s.clahe_clip, tileGridSize=(8, 8)).apply(gray)
    return cv2.GaussianBlur(gray, (s.blur, s.blur), 0)
