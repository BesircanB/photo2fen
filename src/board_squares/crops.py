"""Step 2d: cut one tall crop per square from the ORIGINAL photo, so a standing piece fits whole.

On the flat board a standing piece is smeared over the squares behind it (see 2a). So we only use
the flat board to know WHERE a square is, and cut WHAT stands on it from the photo.

Two ways to choose the crop:

  "upright"  The square's outline in the photo, widened by SIDE_PAD x W left and right and reaching
             UP x W above its lowest point (W = the square's width in the photo). Simple, but it
             assumes pieces stand straight up on screen. In wide or high photos they lean sideways.

  "column"   (default) Imagine a glass box standing on the square, COLUMN_HEIGHT tall (in squares),
             a bit wider than the square (COLUMN_PAD on each side). We rebuild the camera from the
             board (camera.py) to know which way "up" points at this square, and cut a rectangle
             turned to follow it, around the glass box. The crop is straightened, so the piece
             stands upright in the middle of its crop, even where pieces lean in the photo.

Parameters were chosen on ChessReD's TRAIN photos (never on val, renders or your photos):
  upright: tallest kings reach 1.85 W, 99% at most 1.77 W; no piece sticks out more than 0.47 W
           sideways -> UP = 2.15, SIDE_PAD = 0.05.
  column:  COLUMN_HEIGHT = 2.0 squares (a tall king is about 1.7), COLUMN_PAD = 0.05 squares.
           On ChessReD train 99.94% of whole pieces fit (kings 99.4%); on those photos the 1 : 2
           shape, not the height, decides how tall the crop is, so 1.6 to 2.2 all gave the same.
Both crops are grown (never shrunk) to exactly 1 : 2 (width : height), so resizing every crop to
CROP_SIZE never squashes a piece: a too-narrow crop gets wider on both sides, a too-wide one taller.
"""
import cv2
import numpy as np

from src.board_squares.camera import board_camera
from src.board_squares.flatten import SQUARE_PX, FlatBoard
from src.board_squares.squares import SQUARES, square_cell, square_outline

CROP_SIZE = (100, 200)    # width, height of every crop handed to step 3 (1 : 2)
# "upright" method
SIDE_PAD = 0.05           # x W on each side
BELOW_PAD = 0.05          # x W below the square's lowest point (room for small corner errors)
UP = 2.15                 # x W above the square's lowest point
# "column" method
COLUMN_HEIGHT = 2.0       # in squares
COLUMN_PAD = 0.05         # in squares, on every side of the square
METHODS = ("column", "upright")


def upright_box(board: FlatBoard, name: str) -> tuple[float, float, float, float]:
    """(left, top, right, bottom) in photo pixels, "upright" method."""
    outline = square_outline(board, name)
    left, right = outline[:, 0].min(), outline[:, 0].max()
    bottom = outline[:, 1].max()
    width = right - left
    return left - SIDE_PAD * width, bottom - UP * width, right + SIDE_PAD * width, bottom + BELOW_PAD * width


def column_frame(board: FlatBoard, name: str, camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tilted crop for one square, as 3 photo points: (bottom-left, bottom-right, top-left).

    "up" = the direction from the square's middle on the board to the point COLUMN_HEIGHT squares
    straight above it (where the top of a tall king would be). The crop is a rectangle turned so
    that "up" is straight up inside it, so the piece stands upright in the middle of its crop:
        bottom  the square's lowest corner (along "up")
        top     the point COLUMN_HEIGHT squares above the square's middle
        width   the square's width across "up", plus COLUMN_PAD on each side
    then grown to exactly 1 : 2.
    """
    row, col = square_cell(name)
    middle = ((col + 0.5) * SQUARE_PX, (row + 0.5) * SQUARE_PX)
    pad = COLUMN_PAD * SQUARE_PX
    base_corners = [(x, y, 0.0) for x in (col * SQUARE_PX - pad, (col + 1) * SQUARE_PX + pad)
                    for y in (row * SQUARE_PX - pad, (row + 1) * SQUARE_PX + pad)]
    base, top = camera.project([(*middle, 0.0), (*middle, COLUMN_HEIGHT * SQUARE_PX)])
    up = (top - base) / np.linalg.norm(top - base)
    across = np.array([-up[1], up[0]])
    if across[0] < 0:                       # keep "across" pointing to the right on screen
        across = -across
    corners = camera.project(base_corners) - base
    low = (corners @ up).min()
    high = float(np.linalg.norm(top - base))
    half_width = np.abs(corners @ across).max()
    ratio = CROP_SIZE[1] / CROP_SIZE[0]
    if high - low > ratio * 2 * half_width:  # too narrow: widen on both sides
        half_width = (high - low) / ratio / 2
    else:                                   # too wide: reach higher
        high = low + ratio * 2 * half_width
    bottom_left = base + low * up - half_width * across
    bottom_right = base + low * up + half_width * across
    top_left = base + high * up - half_width * across
    return bottom_left, bottom_right, top_left


def to_crop_shape(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Grow a box to exactly CROP_SIZE's shape: wider on both sides, or taller at the top."""
    left, top, right, bottom = box
    ratio = CROP_SIZE[1] / CROP_SIZE[0]
    width, height = right - left, bottom - top
    if height > ratio * width:
        grow = (height / ratio - width) / 2
        return left - grow, top, right + grow, bottom
    return left, bottom - ratio * width, right, bottom


def box_frame(box: tuple[float, float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An upright box (left, top, right, bottom) as 3 points: bottom-left, bottom-right, top-left."""
    left, top, right, bottom = box
    return np.array([left, bottom]), np.array([right, bottom]), np.array([left, top])


def crop_frames(board: FlatBoard, photo_shape: tuple, method: str = "column") -> dict[str, tuple]:
    """All 64 crops as (bottom-left, bottom-right, top-left) photo points, keyed by square name."""
    if method == "column":
        camera = board_camera(board.flat_to_photo, photo_shape)
        return {name: column_frame(board, name, camera) for name in SQUARES}
    if method == "upright":
        return {name: box_frame(to_crop_shape(upright_box(board, name))) for name in SQUARES}
    raise ValueError(f"method must be one of {METHODS}")


def cut(photo: np.ndarray, frame: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """The (possibly tilted) crop from the photo, straightened and resized to CROP_SIZE.
    Parts outside the photo come out black."""
    width, height = CROP_SIZE
    source = np.float32(frame)
    target = np.float32([[0, height], [width, height], [0, 0]])
    matrix = cv2.getAffineTransform(source, target)
    shrink = np.linalg.norm(frame[1] - frame[0]) / width
    if shrink > 2:      # blur first when shrinking a lot, so thin details don't flicker (like INTER_AREA)
        sigma = 0.5 * shrink
        corners = np.vstack([source, source[1] + source[2] - source[0]])   # all 4 corners of the crop
        x0, y0 = np.floor(np.min(corners, axis=0)).astype(int) - 1
        x1, y1 = np.ceil(np.max(corners, axis=0)).astype(int) + 1
        h, w = photo.shape[:2]
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            return np.zeros((height, width, 3), photo.dtype)
        region = cv2.GaussianBlur(photo[y0:y1, x0:x1], (0, 0), sigma)
        matrix = matrix @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
        return cv2.warpAffine(region, matrix, CROP_SIZE, flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return cv2.warpAffine(photo, matrix, CROP_SIZE, flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def tall_crops(photo: np.ndarray, board: FlatBoard, method: str = "column") -> dict[str, np.ndarray]:
    """All 64 crops, keyed by square name in FEN order (a8, b8, ..., h1)."""
    return {name: cut(photo, frame) for name, frame in crop_frames(board, photo.shape, method).items()}
