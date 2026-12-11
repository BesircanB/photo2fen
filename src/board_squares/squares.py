"""Step 2c: give the 64 squares their chess names, a1 to h8.

After orient_board (2b) the flat board is drawn with a8 at the top-left and a1 at the bottom-left
(if the guess is right; the flip button fixes it if not). So a flat-board cell (row, col) is:
    file = "abcdefgh"[col]      (col 0 = a, the left column)
    rank = 8 - row              (row 0 = rank 8, the top row)

SQUARES lists the names row by row from the top-left: a8, b8, ..., h8, a7, ..., h1. That is the
same order a FEN writes the board in, so step 4 can build the FEN straight from this list.
"""
import numpy as np

from src.board_squares.flatten import SQUARE_PX, FlatBoard, cell_corners_in_photo, cell_of_photo_point, map_points

FILES = "abcdefgh"
SQUARES = [FILES[col] + str(8 - row) for row in range(8) for col in range(8)]   # FEN order


def square_name(row: int, col: int) -> str:
    """Chess name of flat-board cell (row, col): (0, 0) -> "a8", (7, 0) -> "a1", (7, 7) -> "h1"."""
    return FILES[col] + str(8 - row)


def square_cell(name: str) -> tuple[int, int]:
    """Flat-board (row, col) of a square name: "a1" -> (7, 0), "e4" -> (4, 4)."""
    return 8 - int(name[1]), FILES.index(name[0])


def square_at(board: FlatBoard, x: float, y: float) -> str | None:
    """Name of the square under photo pixel (x, y), or None if that pixel is off the board."""
    cell = cell_of_photo_point(board, x, y)
    return None if cell is None else square_name(*cell)


def square_outline(board: FlatBoard, name: str) -> np.ndarray:
    """4 x 2 photo pixels of a square's corners (for drawing it, and for the tall crops in 2d)."""
    return cell_corners_in_photo(board, *square_cell(name))


def square_center(board: FlatBoard, name: str) -> np.ndarray:
    """Photo pixel (x, y) of the middle of a square."""
    row, col = square_cell(name)
    return map_points([[(col + 0.5) * SQUARE_PX, (row + 0.5) * SQUARE_PX]], board.flat_to_photo)[0]
