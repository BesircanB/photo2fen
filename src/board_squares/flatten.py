"""Step 2a: flatten the board, so it looks like a top-down (bird's-eye) picture.

The 4 board corners in the photo are matched to the 4 corners of an 800 x 800 square. OpenCV
turns those 4 pairs into a "map" (a 3 x 3 homography matrix) and redraws the board through it.
On the flat board every square is exactly 100 x 100 px, so the 8 x 8 grid is easy to cut.

We keep the map in both directions:
    photo -> flat   to find which square a photo pixel falls in (e.g. the foot of a piece)
    flat -> photo   to find where a square's 4 corners are in the photo (for the tall crops in 2d)

Squares here are just grid cells: (row, col), row 0 = top row of the flat board, col 0 = left
column. Which corner is a1, and so the names a1..h8, are decided later (2b and 2c).

Flattening is only right for things lying flat on the board (the squares). Standing pieces get
stretched, which is why step 2d cuts the pieces from the original photo instead.
"""
from dataclasses import dataclass

import cv2
import numpy as np

SQUARE_PX = 100                     # size of one square on the flat board
BOARD_PX = 8 * SQUARE_PX            # 800

# Where the 4 photo corners go on the flat board, clockwise on screen:
# top-left, top-right, bottom-right, bottom-left.
FLAT_CORNERS = np.array([[0, 0], [BOARD_PX, 0], [BOARD_PX, BOARD_PX], [0, BOARD_PX]], dtype=np.float32)


@dataclass
class FlatBoard:
    image: np.ndarray            # BOARD_PX x BOARD_PX x 3, the board seen from above
    photo_to_flat: np.ndarray    # 3 x 3 map: photo pixel -> flat-board pixel
    flat_to_photo: np.ndarray    # 3 x 3 map: flat-board pixel -> photo pixel


def flatten_board(photo: np.ndarray, corners: np.ndarray) -> FlatBoard:
    """Redraw the board in `photo` as a BOARD_PX x BOARD_PX top-down picture.

    corners: 4 x 2 (x, y) photo pixels of the outer corners of the 8 x 8 squares, going CLOCKWISE
    on screen (as src/board_finder.py gives them). corners[0] lands at the flat board's top-left.
    Counter-clockwise corners would give a mirrored board, so they are refused.
    """
    corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    if signed_area(corners) <= 0:
        raise ValueError("corners must go clockwise on screen (otherwise the board comes out mirrored)")
    photo_to_flat = cv2.getPerspectiveTransform(corners, FLAT_CORNERS)
    flat_to_photo = np.linalg.inv(photo_to_flat)
    image = cv2.warpPerspective(photo, photo_to_flat, (BOARD_PX, BOARD_PX), flags=cv2.INTER_LINEAR)
    return FlatBoard(image, photo_to_flat, flat_to_photo)


def signed_area(quad: np.ndarray) -> float:
    """Shoelace area of 4 points in order. Positive = clockwise on screen (y points down)."""
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def map_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Send N x 2 points through a 3 x 3 map (photo_to_flat or flat_to_photo)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, matrix).reshape(-1, 2)


def cell_of_photo_point(board: FlatBoard, x: float, y: float) -> tuple[int, int] | None:
    """(row, col) of the square that photo pixel (x, y) lies on, or None if it is off the board."""
    fx, fy = map_points([[x, y]], board.photo_to_flat)[0]
    if not (0 <= fx < BOARD_PX and 0 <= fy < BOARD_PX):
        return None
    return int(fy // SQUARE_PX), int(fx // SQUARE_PX)


def cell_corners_in_photo(board: FlatBoard, row: int, col: int) -> np.ndarray:
    """4 x 2 photo pixels of square (row, col)'s corners, clockwise from its top-left on the flat board."""
    left, top = col * SQUARE_PX, row * SQUARE_PX
    right, bottom = left + SQUARE_PX, top + SQUARE_PX
    return map_points([[left, top], [right, top], [right, bottom], [left, bottom]], board.flat_to_photo)


def draw_grid(flat_image: np.ndarray, color: tuple[int, int, int] = (0, 255, 255)) -> np.ndarray:
    """A copy of the flat board with the 8 x 8 grid drawn on it."""
    out = flat_image.copy()
    for i in range(9):
        p = min(i * SQUARE_PX, BOARD_PX - 1)
        cv2.line(out, (p, 0), (p, BOARD_PX - 1), color, 2)
        cv2.line(out, (0, p), (BOARD_PX - 1, p), color, 2)
    return out
