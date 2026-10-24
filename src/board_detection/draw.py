"""Pictures of each stage, from a StageResults. Used by detect_board.py and the stage viewer."""
import cv2
import numpy as np

from src.board_detection.pipeline import StageResults

FONT = cv2.FONT_HERSHEY_SIMPLEX
YELLOW, BLUE, RED, ORANGE = (0, 255, 255), (255, 120, 0), (0, 0, 255), (0, 140, 255)
GREEN, TRUTH_GREEN = (0, 220, 0), (60, 200, 60)


def draw_line(img: np.ndarray, rho: float, theta: float, color: tuple, thickness: int = 1) -> None:
    """Draw an infinite (rho, theta) line across the picture."""
    c, s = np.cos(theta), np.sin(theta)
    x0, y0 = c * rho, s * rho
    p1 = (int(x0 - 3000 * s), int(y0 + 3000 * c))
    p2 = (int(x0 + 3000 * s), int(y0 - 3000 * c))
    cv2.line(img, p1, p2, color, thickness)


def stage_1_preprocess(img: np.ndarray, r: StageResults) -> np.ndarray:
    return cv2.cvtColor(r.gray, cv2.COLOR_GRAY2BGR)


def stage_2_edges(img: np.ndarray, r: StageResults) -> np.ndarray:
    return cv2.cvtColor(r.edges, cv2.COLOR_GRAY2BGR)


def stage_3_lines(img: np.ndarray, r: StageResults) -> np.ndarray:
    p = img.copy()
    for rho, theta in r.lines:
        draw_line(p, rho, theta, YELLOW, 1)
    return p


def stage_4_directions(img: np.ndarray, r: StageResults) -> np.ndarray:
    p = img.copy()
    if r.directions is not None:
        for rho, theta in r.directions[0]:
            draw_line(p, rho, theta, BLUE, 1)
        for rho, theta in r.directions[1]:
            draw_line(p, rho, theta, RED, 1)
    return p


def stage_5_vanishing(img: np.ndarray, r: StageResults) -> np.ndarray:
    """Lines kept by the vanishing-point filter: the first (biggest) group bold, the second thin."""
    p = img.copy()
    for color, sets in ((BLUE, r.line_sets[0]), (RED, r.line_sets[1])):
        for n, group in enumerate(sets):
            for rho, theta in group:
                draw_line(p, rho, theta, color, 2 if n == 0 else 1)
    return p


def stage_6_grid(img: np.ndarray, r: StageResults) -> np.ndarray:
    p = img.copy()
    if r.crossings is not None:
        for x, y in r.crossings:
            if 0 <= x < p.shape[1] and 0 <= y < p.shape[0]:
                cv2.circle(p, (int(x), int(y)), 4, ORANGE, -1)
        for x, y in r.on_grid:
            cv2.circle(p, (int(x), int(y)), 6, GREEN, -1)
    return p


def stage_7_result(img: np.ndarray, r: StageResults, truth: np.ndarray | None = None) -> np.ndarray:
    p = img.copy()
    if truth is not None:
        cv2.polylines(p, [truth.astype(np.int32)], True, TRUTH_GREEN, 4)
    if r.corners is not None:
        cv2.polylines(p, [r.corners.astype(np.int32)], True, RED, 2)
    return p


STAGES = [
    ("1 preprocess (CLAHE + blur)", stage_1_preprocess),
    ("2 edges (Canny)", stage_2_edges),
    ("3 lines (Hough)", stage_3_lines),
    ("4 two directions", stage_4_directions),
    ("5 vanishing points", stage_5_vanishing),
    ("6 grid fit: on grid = green", stage_6_grid),
    ("7 result: red ours, green truth", stage_7_result),
]


def title(picture: np.ndarray, text: str, scale: float = 0.65) -> np.ndarray:
    cv2.putText(picture, text, (8, 26), FONT, scale, (0, 0, 0), 4)
    cv2.putText(picture, text, (8, 26), FONT, scale, (255, 255, 255), 1)
    return picture


def all_stages_row(img: np.ndarray, r: StageResults, truth: np.ndarray | None, size: int = 360) -> np.ndarray:
    """One row with a small picture of every stage."""
    panels = []
    for name, draw in STAGES:
        picture = draw(img, r, truth) if draw is stage_7_result else draw(img, r)
        panels.append(title(cv2.resize(picture, (size, size)), name, 0.55))
    return np.hstack(panels)
