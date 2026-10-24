"""All the numbers (knobs) the board detector uses, in one place. These are what we tune."""
from dataclasses import dataclass


@dataclass
class Settings:
    # Stage 1, preprocess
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
