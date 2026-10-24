"""Small math helpers shared by several stages: where lines cross, and applying a homography to points.

A line is stored as (rho, theta): rho = its distance from the photo's top-left corner,
theta = its angle. The line is every point (x, y) with  x*cos(theta) + y*sin(theta) = rho.
"""
import numpy as np


def intersect(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Crossing points of every line in `a` with every line in `b`: array of shape (len(a), len(b), 2)."""
    r1, t1 = a[:, None, 0], a[:, None, 1]
    r2, t2 = b[None, :, 0], b[None, :, 1]
    det = np.cos(t1) * np.sin(t2) - np.sin(t1) * np.cos(t2)
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    x = (r1 * np.sin(t2) - r2 * np.sin(t1)) / det
    y = (r2 * np.cos(t1) - r1 * np.cos(t2)) / det
    return np.stack([x, y], axis=-1)


def warp_points(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a homography (3 x 3 matrix) to an (..., 2) array of points."""
    flat = points.reshape(-1, 2)
    p = np.hstack([flat, np.ones((len(flat), 1))]) @ h.T
    return (p[:, :2] / p[:, 2:3]).reshape(points.shape)
