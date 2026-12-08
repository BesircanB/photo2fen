"""All the numbers (knobs) the board detector uses, in one place. These are what we tune."""
from dataclasses import dataclass


@dataclass
class Settings:
    # Stage 1, clean up
    clahe_clip: float = 2.0         # CLAHE strength: how much local contrast is boosted
    blur: int = 5                   # Gaussian blur size in pixels (odd); bigger = smoother
    # Stage 2, edges
    edge_percentile: float = 92.0   # Canny's high threshold = this percentile of the photo's gradient strengths
    # Stage 3, lines
    hough_votes: int = 110          # a line needs at least this many edge pixels on it
    max_lines: int = 160            # keep only the strongest lines
    merge_px: float = 9.0           # lines closer than this (in pixels) count as the same line
    # Stage 5, vanishing points
    vp_degrees: float = 1.5         # a line "passes through" the vanishing point if it aims within this angle
    vp_tries: int = 300             # RANSAC guesses for each vanishing point
    # Stage 6, grid fit
    ransac_tries: int = 800         # how many grid guesses RANSAC makes
    grid_tolerance: float = 0.12    # a line is "on the grid" if it's within this fraction of a square
    # Randomness: the same seed gives the same result every run
    seed: int = 0
    # Which version of the detector: "v6" (as tuned on ChessReD) or "v7" (adds the fixes below)
    version: str = "v6"
    # v7 only, board area (board_region.py): edges outside the cluster of X-corners are ignored
    saddle_sigma: float = 2.0       # smoothing before looking for X-corners
    saddle_min: float = 0.15        # an X-corner must be this strong, relative to the photo's strongest ones
    region_join: float = 0.025      # X-corners closer than ~2x this (fraction of photo size) join one cluster
    region_grow: float = 0.04       # grow the cluster's outline by this (fraction of photo size)
    # v7 only, board check (board_check.py): pick the 8 x 8 window whose inner crossings are X-corners
    corner_tolerance: float = 0.15  # an X-corner counts for a crossing within this fraction of a square
    min_inner_corners: int = 25     # give up if the best window has fewer of its 49 inner crossings on X-corners
