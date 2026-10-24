"""Stage 7: choose the exact 8 x 8 board inside the fitted grid, then make its corners precise."""
import cv2
import numpy as np

from src.board_detection.geometry import warp_points


def cell_brightness(gray: np.ndarray, h: np.ndarray, cols: range, rows: range) -> np.ndarray:
    """Average brightness of the middle of every grid cell (NaN where the cell is outside the photo)."""
    offsets = np.linspace(0.25, 0.75, 4)
    c, r, dy, dx = np.meshgrid(np.array(cols), np.array(rows), offsets, offsets, indexing="ij")
    grid_pts = np.stack([c + dx, r + dy], axis=-1)              # (cols, rows, 4, 4, 2)
    img_pts = warp_points(np.linalg.inv(h), grid_pts)
    x, y = img_pts[..., 0], img_pts[..., 1]
    hgt, wid = gray.shape
    inside = ((x >= 0) & (y >= 0) & (x < wid) & (y < hgt)).all(axis=(2, 3))
    values = gray[np.clip(y, 0, hgt - 1).astype(int), np.clip(x, 0, wid - 1).astype(int)].mean(axis=(2, 3))
    return np.where(inside, values, np.nan).T                    # (rows, cols)


def choose_board_window(gray: np.ndarray, h: np.ndarray, grid: np.ndarray) -> tuple[int, int, float] | None:
    """Slide an 8 x 8 window over the fitted grid and score how much it looks like a real board.

    Score = how strongly the 64 cells alternate dark/light, minus how strongly the ring of cells just
    outside keeps alternating. A real board stops at its edge (paper border, table); the carpet's pattern
    or a window shifted by one square doesn't.
    Returns (first column, first row, score) of the best window.
    """
    lo, hi = grid.min(axis=0).astype(int), grid.max(axis=0).astype(int)
    cols = range(lo[0] - 9, hi[0] + 9)
    rows = range(lo[1] - 9, hi[1] + 9)
    bright = cell_brightness(gray, h, cols, rows)
    checker = (-1.0) ** np.add.outer(np.arange(len(rows)), np.arange(len(cols)))
    signed = bright * checker
    best = None
    for i in range(1, len(rows) - 8):
        for j in range(1, len(cols) - 8):
            # Only windows that overlap the lines we actually found
            if not (cols[j] <= hi[0] and cols[j] + 8 >= lo[0] and rows[i] <= hi[1] and rows[i] + 8 >= lo[1]):
                continue
            window = signed[i:i + 8, j:j + 8]
            if np.isnan(window).any():
                continue
            spread = np.std(bright[i:i + 8, j:j + 8]) + 1e-6
            inside = abs(window.mean()) / spread
            ring = np.concatenate([signed[i - 1, j - 1:j + 9], signed[i + 8, j - 1:j + 9],
                                   signed[i:i + 8, j - 1], signed[i:i + 8, j + 8]])
            outside = abs(np.nanmean(ring)) / spread if not np.isnan(ring).all() else 0.0
            score = inside - outside
            if best is None or score > best[2]:
                best = (cols[j], rows[i], score)
    return best


def refine_on_inner_lines(h: np.ndarray, points: np.ndarray, grid: np.ndarray, c0: int, r0: int) -> np.ndarray:
    """Refit the homography on crossings of the board's inner lines only (1..7 in each direction).

    The outer edge sits a few pixels from the thin frame line printed around the board, and the two can
    get mixed up. Inner lines are plain square borders, so fitting on them and extending outward to the
    corners is more precise.
    """
    inner = ((grid[:, 0] > c0) & (grid[:, 0] < c0 + 8) & (grid[:, 1] > r0) & (grid[:, 1] < r0 + 8))
    if inner.sum() < 8:
        return h
    refined, _ = cv2.findHomography(points[inner], grid[inner], cv2.RANSAC, 2.0)
    return h if refined is None else refined
