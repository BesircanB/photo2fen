"""Where is "straight up" in the photo? Used by the tall crops (2d).

A standing piece points straight up from the board. In a photo, "up" is not always the same
direction: in a wide or high photo, pieces near the left edge lean left and pieces near the right
edge lean right. To follow that, we rebuild the camera from the board itself:

  1. The flat-to-photo map (homography) of a flat square board tells us how the board is turned
     and tilted towards the camera, once we know the camera's focal length (zoom).
  2. The focal length comes from the board too: the board's rows and columns are at right angles,
     and only one zoom value makes them look like that. (If the board is seen almost straight from
     above, that can't be measured and we fall back to a typical phone value.)
  3. With the camera known, any 3D point on or above the board can be drawn in the photo. Units are
     flat-board pixels: one square is 100 wide, so a point 200 "up" is two squares above the board.

We assume the photo is not cropped off-centre (the lens centre is the middle of the photo) and that
pixels are square, which holds for phone photos and renders.
"""
from dataclasses import dataclass

import numpy as np

FALLBACK_FOCAL = 1.0      # x the photo's longer side, used when the board can't tell us the zoom


@dataclass
class BoardCamera:
    matrix: np.ndarray      # 3 x 4: (x, y, up, 1) in flat-board units -> photo pixels (homogeneous)
    focal: float            # in pixels
    measured: bool          # False if FALLBACK_FOCAL was used

    def project(self, points: np.ndarray) -> np.ndarray:
        """N x 3 points (x, y, up) in flat-board units -> N x 2 photo pixels."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        q = np.c_[points, np.ones(len(points))] @ self.matrix.T
        return q[:, :2] / q[:, 2:3]


def focal_from_board(flat_to_photo: np.ndarray, center: tuple[float, float]) -> float | None:
    """Focal length (px) that makes the board's two directions meet at a right angle, or None."""
    h = flat_to_photo / flat_to_photo[2, 2]
    cx, cy = center
    v1, v2 = h[:, 0], h[:, 1]          # where the board's columns and rows head to in the photo
    a = (v1[0] - cx * v1[2]) * (v2[0] - cx * v2[2]) + (v1[1] - cy * v1[2]) * (v2[1] - cy * v2[2])
    b = v1[2] * v2[2]
    if abs(b) < 1e-12 or -a / b <= 0:
        return None
    return float(np.sqrt(-a / b))


def board_camera(flat_to_photo: np.ndarray, photo_shape: tuple) -> BoardCamera:
    """Rebuild the camera from the flat-to-photo map. Height ("up") is positive towards the camera side."""
    height, width = photo_shape[:2]
    center = (width / 2, height / 2)
    longer = max(width, height)
    focal = focal_from_board(flat_to_photo, center)
    measured = focal is not None and 0.3 * longer < focal < 5 * longer
    if not measured:
        focal = FALLBACK_FOCAL * longer
    k = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1.0]])
    m = np.linalg.inv(k) @ (flat_to_photo / flat_to_photo[2, 2])
    scale = 2 / (np.linalg.norm(m[:, 0]) + np.linalg.norm(m[:, 1]))
    r1, r2, t = m[:, 0] * scale, m[:, 1] * scale, m[:, 2] * scale
    if t[2] < 0:                       # the board must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    rotation = np.stack([r1, r2, r3], axis=1)
    if (-rotation.T @ t)[2] < 0:       # "up" must point to the side of the board the camera is on
        r3 = -r3
    return BoardCamera(k @ np.stack([r1, r2, r3, t], axis=1), focal, measured)
