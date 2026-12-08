"""Run all board detection stages in order: photo -> 4 board corners.

    1 clean up      grayscale + CLAHE + blur          (edges.py)
    2 edges         Canny                             (edges.py)
    3 lines         Hough
    4 directions    split into rows / columns
    5 vanishing     keep lines meeting at a common far point         (RANSAC #1)
    6 grid          fit a regular grid                               (RANSAC #2 + homography)
    7 board_check   choose the 8 x 8 board, refine on inner lines

Version v7 (Settings.version = "v7") changes three things, all built on X-corners (where four squares meet):
    2b  find the X-corners and drop edges away from their cluster (wood grain, table edge)  (board_region.py)
    6   judge each grid guess by how many X-corners land on its crossings                  (grid.py)
    7   choose the 8 x 8 window by X-corners, then by the strongest dark/light alternation  (board_check.py)
and gives up when the best window has too few X-corners. At the end it refits the board on the 49 inner
X-corners, each measured to a fraction of a pixel (board_check.py). "v6" (default) runs exactly as before.

Every stage's output is kept in a StageResults object, so it can be drawn or shown in the viewer.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.board_detection.board_region import board_region_mask, saddle_points
from src.board_detection.board_check import (choose_board_window, choose_board_window_by_corners,
                                             refine_on_inner_lines, refit_on_subpixel_corners)
from src.board_detection.directions import merge_and_sort, split_directions
from src.board_detection.edges import clean_up, find_edges
from src.board_detection.geometry import intersect, warp_points
from src.board_detection.grid import fit_grid, fit_grid_to_corners
from src.board_detection.lines import find_lines
from src.board_detection.settings import Settings
from src.board_detection.vanishing import vanishing_point_line_sets


@dataclass
class StageResults:
    """What each stage produced for one photo. Fields stay None after the stage where it stopped."""
    gray: np.ndarray | None = None              # 1: cleaned grayscale photo
    edges: np.ndarray | None = None             # 2: edge image (white = edge)
    saddles: np.ndarray | None = None           # 2b (v7 only): X-corners (x, y), where four squares meet
    region: np.ndarray | None = None            #    rough board area around them; edges outside it removed
    lines: np.ndarray | None = None             # 3: all Hough lines, (rho, theta)
    directions: tuple | None = None             # 4: (lines of direction A, lines of direction B)
    line_sets: tuple = field(default_factory=lambda: ([], []))   # 5: vanishing-point groups per direction
    rows: np.ndarray | None = None              # 6: the winning candidate's row lines
    cols: np.ndarray | None = None              #    ... and column lines
    crossings: np.ndarray | None = None         #    all crossings of those lines
    on_grid: np.ndarray | None = None           #    crossings that fit the grid
    homography: np.ndarray | None = None        # 7: photo -> grid coordinates (one square = 1)
    window: tuple | None = None                 #    (first column, first row, board score)
    corners: np.ndarray | None = None           #    the answer: 4 corners in photo pixels
    stopped_at: str = ""                        # name of the stage that failed, if any


def run_pipeline(img: np.ndarray, s: Settings = Settings()) -> StageResults:
    r = StageResults()
    # Fix both random number sources per photo, so a photo's result never depends on which photos
    # ran before it (or on how many run at the same time). OpenCV's k-means uses its own generator.
    rng = np.random.default_rng(s.seed)
    cv2.setRNGSeed(s.seed)

    r.gray = clean_up(img, s)                                    # 1
    r.edges = find_edges(r.gray, s)                              # 2
    if s.version == "v7":                                        # 2b: drop edges away from the board
        r.saddles = saddle_points(r.gray, s)
        r.region = board_region_mask(r.saddles, r.gray.shape, s)
        if r.region is not None:
            r.edges = r.edges & r.region
    r.lines = find_lines(r.edges, s)                             # 3

    r.directions = split_directions(r.lines)                     # 4
    if r.directions is None:
        r.stopped_at = "directions"
        return r

    center = np.array([img.shape[1] / 2, img.shape[0] / 2])      # 5
    r.line_sets = (vanishing_point_line_sets(r.directions[0], center, rng, s),
                   vanishing_point_line_sets(r.directions[1], center, rng, s))

    # 6 + 7 for every combination of line sets; the one that looks most like a real board wins
    best = None
    for a in r.line_sets[0]:
        for b in r.line_sets[1]:
            rows, cols = merge_and_sort(a, b, center, s), merge_and_sort(b, a, center, s)
            if len(rows) < 3 or len(cols) < 3:
                continue
            crossings = intersect(rows, cols)
            if s.version == "v7":
                fit = fit_grid_to_corners(crossings, r.saddles, rng, s)
            else:
                fit = fit_grid(crossings, rng, s)
            if fit is None:
                continue
            h, on_grid, grid = fit
            if s.version == "v7":
                window = choose_board_window_by_corners(r.gray, h, grid, r.saddles, s.corner_tolerance)
            else:
                window = choose_board_window(r.gray, h, grid)
            if window is None:
                continue
            if best is None or window[2] > best["window"][2]:
                best = dict(rows=rows, cols=cols, crossings=crossings, h=h, on_grid=on_grid, grid=grid, window=window)
    if best is None:
        r.stopped_at = "grid"
        return r
    if s.version == "v7" and best["window"][2] < s.min_inner_corners:
        r.stopped_at = "board_check"          # no grid has enough real X-corners: better no answer than a wrong one
        return r

    r.rows, r.cols = best["rows"], best["cols"]
    r.crossings, r.on_grid, r.window = best["crossings"].reshape(-1, 2), best["on_grid"], best["window"]
    c0, r0, _ = best["window"]
    r.homography = refine_on_inner_lines(best["h"], best["on_grid"], best["grid"], c0, r0)
    board = np.array([[c0, r0], [c0 + 8, r0], [c0 + 8, r0 + 8], [c0, r0 + 8]], dtype=float)
    r.corners = warp_points(np.linalg.inv(r.homography), board)
    if s.version == "v7":                                     # refit on the exact X-corner positions
        refit = refit_on_subpixel_corners(r.gray, r.homography, c0, r0)
        if refit is not None:
            r.homography = refit
            r.corners = warp_points(np.linalg.inv(refit), board)
    return r


def find_board_corners(img: np.ndarray, s: Settings = Settings()) -> np.ndarray | None:
    """Just the answer: the 4 board corners in photo pixels (clockwise), or None if no board was found."""
    return run_pipeline(img, s).corners
