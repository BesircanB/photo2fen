"""Stage 6: fit a regular grid to the lines. RANSAC #2 + homography.

Guess: "these 2 row lines and 2 column lines are grid lines". Their 4 crossings define a homography that
straightens the board. Under the right guess, every real board line lands on a whole number (0, 1, ... 8).
Repeat many times, keep the guess where the most lines line up, then refit it on all of them.
"""
import cv2
import numpy as np

from src.board_detection.geometry import warp_points
from src.board_detection.settings import Settings


def place_lines(positions: np.ndarray, tolerance: float) -> tuple[int, np.ndarray, int]:
    """Guess how many squares apart the two chosen lines are (k = 1..8).

    `positions` says where each line sits when the two chosen lines are put at 0 and 1. With the right k,
    k * position is a whole number for every real grid line. Score = how many lines land on different
    whole numbers; a wrong k piles lines onto the same number or between numbers. Ties go to the smaller k.
    Returns (k, which lines fit, score).
    """
    best = (1, np.zeros(len(positions), bool), 0)
    for k in range(1, 9):
        scaled = positions * k
        fits = (np.abs(scaled - np.round(scaled)) < tolerance) & (np.abs(scaled) <= 10)
        score = len(np.unique(np.round(scaled[fits])))
        if score > best[2]:
            best = (k, fits, score)
    return best


def line_positions(h: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grid position of every line under homography h: column lines by x, row lines by y (median along the line)."""
    uv = warp_points(h, points)
    with np.errstate(invalid="ignore"):
        cols = np.nanmedian(uv[:, :, 0], axis=0)
        rows = np.nanmedian(uv[:, :, 1], axis=1)
    return cols, rows


def fit_grid(points: np.ndarray, rng: np.random.Generator,
             s: Settings) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """`points[i, j]` is where row line i crosses column line j.

    Returns (homography photo -> grid coordinates, inlier photo points, their whole-number grid coordinates),
    or None if no grid of at least 3 x 3 lines was found.
    """
    n_rows, n_cols = points.shape[:2]
    if n_rows < 2 or n_cols < 2:
        return None
    best = None
    for _ in range(s.ransac_tries):
        r1, r2 = np.sort(rng.choice(n_rows, 2, replace=False))
        c1, c2 = np.sort(rng.choice(n_cols, 2, replace=False))
        src = np.float32([points[r1, c1], points[r1, c2], points[r2, c2], points[r2, c1]])
        dst = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        h = cv2.getPerspectiveTransform(src, dst)
        cols, rows = line_positions(h, points)
        kx, _, col_score = place_lines(cols, s.grid_tolerance)
        ky, _, row_score = place_lines(rows, s.grid_tolerance)
        score = col_score * row_score
        if best is None or score > best[0]:
            best = (score, np.diag([kx, ky, 1.0]) @ h)
    if best[0] < 9:   # fewer than 3 x 3 grid lines
        return None
    h = best[1]   # photo -> grid coordinates where one square = 1

    # Refine: keep lines that sit on whole numbers, refit the homography on all their crossings
    for _ in range(3):
        cols, rows = line_positions(h, points)
        col_ok = np.abs(cols - np.round(cols)) < s.grid_tolerance
        row_ok = np.abs(rows - np.round(rows)) < s.grid_tolerance
        if col_ok.sum() < 3 or row_ok.sum() < 3:
            return None
        src = points[np.ix_(row_ok, col_ok)].reshape(-1, 2)
        dst = np.stack(np.meshgrid(np.round(cols[col_ok]), np.round(rows[row_ok])), axis=-1).reshape(-1, 2)
        h_new, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if h_new is None:
            return None
        h = h_new
    return h, src, dst


def corner_hits(uv: np.ndarray, tolerance: float) -> np.ndarray:
    """Which points sit within `tolerance` (fraction of a square) of a whole-number grid crossing."""
    return np.linalg.norm(uv - np.round(uv), axis=1) < tolerance


GRID_REACH = 16   # grid coordinates looked at: -16 .. +24 squares (the board can lie beyond the 2 guessed lines)


def best_window_corner_count(uv: np.ndarray, tolerance: float) -> int:
    """Most X-corners any 8 x 8 window has on its 7 x 7 inner crossings (each crossing counted once).

    `uv` are the X-corners in grid coordinates. A real board gives up to 49. A grid with squares half
    the right size, or one made of wood or piece lines, gives far fewer.
    """
    crossings = np.round(uv[corner_hits(uv, tolerance)]).astype(int) + GRID_REACH
    size = 3 * GRID_REACH
    keep = ((crossings >= 0) & (crossings < size)).all(axis=1)
    occupied = np.zeros((size, size), np.int32)
    occupied[crossings[keep, 1], crossings[keep, 0]] = 1
    summed = np.pad(occupied.cumsum(0).cumsum(1), ((1, 0), (1, 0)))   # summed[i, j] = total above-left
    windows = summed[7:, 7:] - summed[:-7, 7:] - summed[7:, :-7] + summed[:-7, :-7]
    return int(windows.max())


def fit_grid_to_corners(points: np.ndarray, saddles: np.ndarray, rng: np.random.Generator,
                        s: Settings) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Version v7 of fit_grid: guesses still come from the lines, but they are judged by the X-corners.

    Each guess (2 row lines + 2 column lines, and how many squares apart they are, as in fit_grid) is
    scored by how many real X-corners its best 8 x 8 window has on its inner crossings (at most 49).
    Lines from wood grain or piece edges can line up nicely, but their crossings are not X-corners,
    so they score low.
    Returns (homography photo -> grid coordinates, X-corners on the grid, their grid coordinates) or None.
    """
    n_rows, n_cols = points.shape[:2]
    if n_rows < 2 or n_cols < 2 or len(saddles) < 9:
        return None
    saddles = saddles.astype(float)
    dst = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    best_count, best_h = 0, None
    for _ in range(s.ransac_tries):
        r1, r2 = np.sort(rng.choice(n_rows, 2, replace=False))
        c1, c2 = np.sort(rng.choice(n_cols, 2, replace=False))
        src = np.float32([points[r1, c1], points[r1, c2], points[r2, c2], points[r2, c1]])
        if not np.isfinite(src).all() or np.abs(src).max() > 1e5:
            continue
        h = cv2.getPerspectiveTransform(src, dst)
        cols, rows = line_positions(h, points)
        kx, _, _ = place_lines(cols, s.grid_tolerance)
        ky, _, _ = place_lines(rows, s.grid_tolerance)
        h = np.diag([kx, ky, 1.0]) @ h
        count = best_window_corner_count(warp_points(h, saddles), s.corner_tolerance)
        if count > best_count:
            best_count, best_h = count, h
    if best_h is None or best_count < 9:
        return None

    # Refine: refit on the X-corners that sit on crossings, a few times
    h = best_h
    for _ in range(3):
        uv = warp_points(h, saddles)
        on = corner_hits(uv, s.corner_tolerance) & (np.abs(uv) < GRID_REACH).all(axis=1)
        if on.sum() < 9:
            return None
        h_new, _ = cv2.findHomography(saddles[on], np.round(uv[on]), cv2.RANSAC, 3.0)
        if h_new is None:
            return None
        h = h_new
    uv = warp_points(h, saddles)
    on = corner_hits(uv, s.corner_tolerance) & (np.abs(uv) < 2 * GRID_REACH).all(axis=1)
    return h, saddles[on], np.round(uv[on])
