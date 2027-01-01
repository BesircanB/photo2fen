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


def choose_board_window_by_corners(gray: np.ndarray, h: np.ndarray, grid: np.ndarray,
                                   saddles: np.ndarray, tolerance: float) -> tuple[int, int, float] | None:
    """Version v7: choose the 8 x 8 window from the X-corners first, then from the checker pattern.

    1. On a real board, the 7 x 7 crossings inside the board are X-corners (four squares meet). Count
       them for every window. Wood grain or a grid of piece edges has almost none.
    2. A window shifted by one row loses only one row of X-corners (7), and pieces can hide that many
       on the real board. So among windows within 7 of the best count, take the one whose 64 cells
       alternate dark/light most strongly (in grey levels). The mat's plain white border strip
       doesn't alternate, so a window that includes it loses to the real board.
    Returns (first column, first row, X-corner count of that window), or None when there is no window.
    """
    if len(saddles) == 0:
        return None
    uv = warp_points(h, saddles.astype(float))                    # X-corners in grid coordinates
    nearest = np.round(uv)
    close = np.linalg.norm(uv - nearest, axis=1) < tolerance
    crossings = {(int(u), int(v)) for u, v in nearest[close]}     # grid crossings that are X-corners
    lo, hi = grid.min(axis=0).astype(int), grid.max(axis=0).astype(int)
    counts = {(c0, r0): sum((c, r) in crossings for c in range(c0 + 1, c0 + 8) for r in range(r0 + 1, r0 + 8))
              for c0 in range(lo[0] - 8, hi[0] + 1) for r0 in range(lo[1] - 8, hi[1] + 1)}
    if not counts or max(counts.values()) == 0:
        return None
    most = max(counts.values())
    contenders = [w for w, n in counts.items() if n >= most - 7]
    alternation = {w: checker_amplitude(gray, h, *w) for w in contenders}
    c0, r0 = max(alternation, key=alternation.get)
    return c0, r0, float(counts[(c0, r0)])


def checker_amplitude(gray: np.ndarray, h: np.ndarray, c0: int, r0: int) -> float:
    """How strongly the 64 cells of one window alternate dark/light, in grey levels (0 if outside the photo).

    Half the difference between the average 'light' and 'dark' cells: about 70 on a clean board,
    near 0 on wood or on the mat's white border.
    """
    bright = cell_brightness(gray, h, range(c0, c0 + 8), range(r0, r0 + 8))
    if np.isnan(bright).any():
        return 0.0
    checker = (-1.0) ** np.add.outer(np.arange(8), np.arange(8))
    return float(abs((bright * checker).mean()))


def refit_on_subpixel_corners(gray: np.ndarray, h: np.ndarray, c0: int, r0: int) -> np.ndarray | None:
    """Version v7 alternative: refit the homography on the 49 inner X-corners, each refined between pixels.

    Start from where the grid says each inner crossing is, let OpenCV's cornerSubPix move it onto the
    exact X-corner (search window ~1/4 square), drop corners that moved too far (hidden by a piece),
    then fit one homography to all the rest at once.
    Returns photo -> grid homography, or None if fewer than 12 corners survived.
    """
    grid_pts = np.array([[c, r] for r in range(r0 + 1, r0 + 8) for c in range(c0 + 1, c0 + 8)], float)
    guess = warp_points(np.linalg.inv(h), grid_pts)
    one_square = np.linalg.norm(warp_points(np.linalg.inv(h), grid_pts + [1, 0]) - guess, axis=1)
    if not np.isfinite(one_square).any():
        return None
    half_window = int(np.clip(np.nanmedian(one_square) / 4, 3, 12))
    img_h, img_w = gray.shape[:2]
    margin = half_window + 1
    inside = (
        np.isfinite(guess).all(axis=1)
        & np.isfinite(one_square)
        & (guess[:, 0] >= margin) & (guess[:, 0] < img_w - margin)
        & (guess[:, 1] >= margin) & (guess[:, 1] < img_h - margin)
    )
    if inside.sum() < 12:
        return None
    grid_pts, guess, one_square = grid_pts[inside], guess[inside], one_square[inside]
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = cv2.cornerSubPix(gray, guess.astype(np.float32).reshape(-1, 1, 2), (half_window, half_window),
                               (-1, -1), stop).reshape(-1, 2)
    kept = np.linalg.norm(refined - guess, axis=1) < 0.15 * one_square
    if kept.sum() < 12:
        return None
    refit, _ = cv2.findHomography(refined[kept], grid_pts[kept], cv2.RANSAC, 1.5)
    return refit
