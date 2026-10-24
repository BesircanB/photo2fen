"""Stage 5: keep only lines that meet at a common far-away point (the vanishing point). RANSAC #1.

Parallel lines on the board all point to the same spot in the photo, like train tracks meeting at the
horizon. Fake lines through pieces, the carpet or the wood point anywhere, so they don't share it.
"""
import numpy as np

from src.board_detection.settings import Settings


def vanishing_point_line_sets(lines: np.ndarray, center: np.ndarray, rng: np.random.Generator,
                              s: Settings, how_many: int = 2) -> list[np.ndarray]:
    """Up to `how_many` groups of lines that each share a vanishing point, biggest group first.

    The biggest group is usually the board, but sometimes the carpet has more lines, so we also keep
    the second group and let the board check at the end decide.
    """
    sets, remaining = [], lines
    for _ in range(how_many):
        if len(remaining) < 3:
            break
        mask = vanishing_point_mask(remaining, center, rng, s)
        if mask is None or mask.sum() < 3:
            break
        sets.append(remaining[mask])
        remaining = remaining[~mask]
    return sets


def vanishing_point_mask(lines: np.ndarray, center: np.ndarray, rng: np.random.Generator,
                         s: Settings, size: tuple[int, int] = (1024, 1024)) -> np.ndarray | None:
    """Which lines pass through one common point.

    RANSAC: take two random lines, their crossing is a candidate vanishing point, count the lines that
    aim at it; keep the candidate most lines aim at.
    """
    cos, sin = np.cos(lines[:, 1]), np.sin(lines[:, 1])
    homogeneous = np.stack([cos, sin, -lines[:, 0]], axis=1)            # line: x cos + y sin - rho = 0
    # Point on each line closest to the image centre, and the line's direction
    offset = center @ np.stack([cos, sin]) - lines[:, 0]
    foot = center - offset[:, None] * np.stack([cos, sin], axis=1)
    direction = np.stack([-sin, cos], axis=1)

    best_mask, best_count = None, 0
    for _ in range(s.vp_tries):
        i, j = rng.choice(len(lines), 2, replace=False)
        vp = np.cross(homogeneous[i], homogeneous[j])                  # crossing of two lines, homogeneous
        if abs(vp[2]) < 1e-9:
            to_vp = np.tile(vp[:2], (len(lines), 1))                   # vanishing point at infinity: a direction
        else:
            x, y = vp[:2] / vp[2]
            if 0 <= x <= size[0] and 0 <= y <= size[1]:
                continue   # a board's vanishing point lies outside the photo; inside = a fan of fake lines
            to_vp = vp[:2] / vp[2] - foot
        norm = np.linalg.norm(to_vp, axis=1) + 1e-9
        cos_angle = np.abs((to_vp * direction).sum(axis=1)) / norm
        mask = cos_angle > np.cos(np.radians(s.vp_degrees))
        if mask.sum() > best_count:
            best_mask, best_count = mask, mask.sum()
    return best_mask
