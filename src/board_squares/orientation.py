"""Step 2b: turn the board so a dark corner (a1 or h8) is at the flat board's bottom-left.

On every chessboard a1 and h8 are dark, h1 and a8 are light. So on a correctly turned flat board,
square (row, col) is dark exactly when row + col is odd (bottom-left = row 7, col 0 = a1).

How we decide, without being fooled by pieces:
  1. Flatten the board and measure each square's brightness: the median gray value of its middle
     half (the edges are skipped, since grid lines and neighbours bleed in there).
  2. Split the 64 squares into the two checker groups (row + col odd / even), 32 each.
  3. The group with the darker median is the dark squares. Medians ignore the minority of squares
     that a piece of the "wrong" colour covers (a black piece on a light square, etc.).
  4. If the odd group is not the dark one, turn the corners a quarter turn.
"strength" = how much darker the dark group is (gray levels, 0-255). Small = unsure.

After this, bottom-left is a1 or h8. Colour can't tell those apart. The default guess is that White
sits nearest the camera (the a1-h1 edge is the one lowest in the photo), and the app's flip button
turns the board half a circle if that guess is wrong.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from src.board_squares.flatten import SQUARE_PX, FlatBoard, flatten_board

DARK_GROUP = (np.add.outer(np.arange(8), np.arange(8)) % 2) == 1   # True where a correctly turned board is dark
MARGIN = SQUARE_PX // 4        # skip the outer quarter of each square on every side


@dataclass
class OrientedBoard:
    corners: np.ndarray     # 4 x 2 photo pixels in the order a8, h8, h1, a1 (clockwise), if the guess is right
    board: FlatBoard        # flat board drawn with that order: a8 top-left, a1 bottom-left
    strength: float         # dark-square rule: how much darker the dark group is (gray levels)


def square_brightness(flat_image: np.ndarray) -> np.ndarray:
    """8 x 8 median gray value of the middle half of every square."""
    gray = cv2.cvtColor(flat_image, cv2.COLOR_BGR2GRAY)
    values = np.empty((8, 8))
    for row in range(8):
        for col in range(8):
            top, left = row * SQUARE_PX + MARGIN, col * SQUARE_PX + MARGIN
            values[row, col] = np.median(gray[top:top + SQUARE_PX - 2 * MARGIN, left:left + SQUARE_PX - 2 * MARGIN])
    return values


def dark_square_rule(photo: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, FlatBoard, float]:
    """Corners (4 x 2, clockwise, any starting corner) turned so the flat board's bottom-left is dark.

    Returns (corners, flat board, strength). A quarter turn swaps the two checker groups, so one
    measurement is enough: if the odd group is lighter, the corners are rolled by one.
    """
    corners = np.asarray(corners, dtype=np.float64)
    board = flatten_board(photo, corners)
    brightness = square_brightness(board.image)
    odd, even = np.median(brightness[DARK_GROUP]), np.median(brightness[~DARK_GROUP])
    if odd <= even:
        return corners, board, float(even - odd)
    turned = np.roll(corners, -1, axis=0)        # new top-left = old top-right: a quarter turn
    return turned, flatten_board(photo, turned), float(odd - even)


def flip(corners: np.ndarray) -> np.ndarray:
    """Half a turn: swaps a1 <-> h8 (and h1 <-> a8). This is what the app's flip button does."""
    return np.roll(np.asarray(corners), 2, axis=0)


def white_near_camera(corners: np.ndarray) -> np.ndarray:
    """Of the two half-turn options, keep the one whose a1-h1 edge (corners 2 and 3) is lower in the photo."""
    flipped = flip(corners)
    edge_height = lambda c: c[2, 1] + c[3, 1]       # y grows downwards, so bigger = lower in the photo
    return corners if edge_height(corners) >= edge_height(flipped) else flipped


def orient_board(photo: np.ndarray, corners: np.ndarray) -> OrientedBoard:
    """Dark-square rule, then the default guess "White is near the camera"."""
    dark_corners, board, strength = dark_square_rule(photo, corners)
    guessed = white_near_camera(dark_corners)
    if guessed is not dark_corners:
        board = flatten_board(photo, guessed)
    return OrientedBoard(guessed, board, strength)
