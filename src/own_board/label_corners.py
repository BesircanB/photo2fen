"""Click the 4 corners of the 8x8 squares on your own board photos.

Run from the project folder:
    python -m src.own_board.label_corners C:\\Users\\besircan\\Desktop\\chess-board-mydata

Each photo opens in a window. Click the 4 OUTER corners of the 64 squares
(not the mat's border), in this order: a1, h1, h8, a8 (go around the board).
The letters and numbers printed on the mat tell you where a1 is.

    left click   put the next corner, or grab a corner and drag it
    arrow keys   move the last touched corner by 1 pixel (watch the zoom box)
    Z            undo the last corner
    Enter        save this photo and go to the next one
    S            skip this photo (nothing saved)
    B            go back to the previous photo (to fix it)
    Esc          save and quit; run again later to continue where you stopped

The zoom box in the top corner shows the area under the mouse 4x larger,
so you can put the corner exactly on the point.

Saves corners.json in the photo folder (or --out), after every photo:
    {"IMG_20261206_195233.jpg": [[x, y], [x, y], [x, y], [x, y]], ...}
Points are in full-size photo pixels, in the order a1, h1, h8, a8.
Photos are read with cv2.imread, which turns phone photos upright using the
EXIF tag, the same way the Colab notebook reads them, so the points match.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}
CORNER_NAMES = ["a1", "h1", "h8", "a8"]
WINDOW = "label corners"

GRAB_RADIUS = 15  # screen pixels: clicking this close to a corner grabs it
ZOOM = 4
ZOOM_BOX = 280  # screen pixels, the zoom box is square

KEY_ENTER = {13, 10}
KEY_ESC = 27
# Arrow key codes from cv2.waitKeyEx: Windows, then Linux (GTK/Qt)
KEY_LEFT = {2424832, 65361}
KEY_UP = {2490368, 65362}
KEY_RIGHT = {2555904, 65363}
KEY_DOWN = {2621440, 65364}

GREEN = (0, 220, 0)
YELLOW = (0, 230, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def find_photos(folder: Path) -> list[Path]:
    photos = sorted(
        (p for p in folder.rglob("*") if p.suffix.lower() in PHOTO_SUFFIXES),
        key=lambda p: str(p.relative_to(folder)).lower(),
    )
    names: dict[str, Path] = {}
    for p in photos:
        if p.name in names:
            sys.exit(f"Two photos have the same name, corners.json can't tell them apart:\n  {names[p.name]}\n  {p}")
        names[p.name] = p
    return photos


def load_corners(path: Path) -> dict[str, list[list[float]]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_corners(path: Path, corners: dict[str, list[list[float]]]) -> None:
    # Write to a temporary file first so a crash never leaves a half-written corners.json
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(corners, indent=1), encoding="utf-8")
    os.replace(temporary, path)


class PhotoLabeler:
    """Holds one photo and its clicked corners; knows how to draw itself."""

    def __init__(self, photo: np.ndarray, max_width: int, max_height: int,
                 points: list[list[float]] | None = None):
        self.photo = photo
        height, width = photo.shape[:2]
        self.scale = min(max_width / width, max_height / height, 1.0)
        self.screen = cv2.resize(photo, (round(width * self.scale), round(height * self.scale)),
                                 interpolation=cv2.INTER_AREA)
        self.points: list[np.ndarray] = [np.array(p, dtype=float) for p in (points or [])]
        self.mouse = np.array([-1.0, -1.0])  # in photo pixels
        self.dragging: int | None = None
        self.last_touched: int | None = len(self.points) - 1 if self.points else None

    # --- screen pixels <-> photo pixels (pixel centers line up) ---
    def to_photo(self, x: float, y: float) -> np.ndarray:
        return (np.array([x, y], dtype=float) + 0.5) / self.scale - 0.5

    def to_screen(self, point: np.ndarray) -> np.ndarray:
        return (point + 0.5) * self.scale - 0.5

    def clamp(self, point: np.ndarray) -> np.ndarray:
        height, width = self.photo.shape[:2]
        return np.clip(point, [0, 0], [width - 1, height - 1])

    # --- input ---
    def on_mouse(self, event: int, x: int, y: int, flags: int = 0, param=None) -> None:
        here = self.clamp(self.to_photo(x, y))
        self.mouse = here
        if event == cv2.EVENT_LBUTTONDOWN:
            nearest = self.nearest_point(x, y)
            if nearest is not None:
                self.dragging = nearest
            elif len(self.points) < 4:
                self.points.append(here.copy())
                self.dragging = len(self.points) - 1
            self.last_touched = self.dragging
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging is not None:
            self.points[self.dragging] = here.copy()
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = None

    def nearest_point(self, x: int, y: int) -> int | None:
        if not self.points:
            return None
        distances = [np.linalg.norm(self.to_screen(p) - [x, y]) for p in self.points]
        i = int(np.argmin(distances))
        return i if distances[i] <= GRAB_RADIUS else None

    def undo(self) -> None:
        if self.points:
            self.points.pop()
        self.dragging = None
        self.last_touched = len(self.points) - 1 if self.points else None

    def nudge(self, dx: int, dy: int) -> None:
        if self.last_touched is not None and self.last_touched < len(self.points):
            moved = self.clamp(self.points[self.last_touched] + [dx, dy])
            self.points[self.last_touched] = moved
            self.mouse = moved.copy()  # show the moved corner in the zoom box

    def result(self) -> list[list[float]]:
        return [[round(float(x), 1), round(float(y), 1)] for x, y in self.points]

    # --- drawing ---
    def render(self, status: str) -> np.ndarray:
        canvas = self.screen.copy()
        screen_points = [self.to_screen(p) for p in self.points]
        if len(screen_points) >= 2:
            closed = len(screen_points) == 4
            cv2.polylines(canvas, [np.round(screen_points).astype(np.int32)], closed, YELLOW, 1, cv2.LINE_AA)
        for i, p in enumerate(screen_points):
            center = tuple(int(round(v)) for v in p)
            cv2.circle(canvas, center, 6, GREEN, 1, cv2.LINE_AA)
            cv2.circle(canvas, center, 1, GREEN, -1)
            put_text(canvas, CORNER_NAMES[i], (center[0] + 8, center[1] - 8), GREEN)
        self.draw_zoom_box(canvas)
        next_hint = f"click {CORNER_NAMES[len(self.points)]}" if len(self.points) < 4 else "Enter = save, next photo"
        bar = canvas[-30:]
        bar[:] = (bar * 0.3).astype(np.uint8)  # darken a strip at the bottom for the text
        cv2.putText(canvas, f"{status}   |   {next_hint}   |   Z undo  S skip  B back  Esc quit",
                    (10, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return canvas

    def draw_zoom_box(self, canvas: np.ndarray) -> None:
        if self.mouse[0] < 0:
            return
        half = ZOOM_BOX / (2 * ZOOM)  # photo pixels from the center to the box edge
        cx, cy = self.mouse
        # Map photo pixels to zoom box pixels: box = (photo - (center - half)) * ZOOM
        matrix = np.array([[ZOOM, 0, -(cx - half) * ZOOM], [0, ZOOM, -(cy - half) * ZOOM]], dtype=np.float64)
        crop = cv2.warpAffine(self.photo, matrix, (ZOOM_BOX, ZOOM_BOX), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=BLACK)
        for i, p in enumerate(self.points):
            q = (p - [cx - half, cy - half]) * ZOOM + (ZOOM - 1) / 2
            if -20 < q[0] < ZOOM_BOX + 20 and -20 < q[1] < ZOOM_BOX + 20:
                center = (int(round(q[0])), int(round(q[1])))
                cv2.circle(crop, center, 10, GREEN, 1, cv2.LINE_AA)
                cv2.circle(crop, center, 2, GREEN, -1)
                put_text(crop, CORNER_NAMES[i], (center[0] + 12, center[1] - 12), GREEN)
        middle = ZOOM_BOX // 2
        cv2.line(crop, (middle, 0), (middle, ZOOM_BOX), RED, 1)
        cv2.line(crop, (0, middle), (ZOOM_BOX, middle), RED, 1)
        cv2.rectangle(crop, (0, 0), (ZOOM_BOX - 1, ZOOM_BOX - 1), WHITE, 2)
        # Put the box in the screen corner opposite the mouse so it never hides the point you click
        mouse_on_screen = self.to_screen(self.mouse)
        x0 = 8 if mouse_on_screen[0] > canvas.shape[1] / 2 else canvas.shape[1] - ZOOM_BOX - 8
        y0 = 8 if mouse_on_screen[1] > canvas.shape[0] / 2 else canvas.shape[0] - ZOOM_BOX - 40
        if canvas.shape[0] >= ZOOM_BOX + 16 and canvas.shape[1] >= ZOOM_BOX + 16:
            canvas[y0:y0 + ZOOM_BOX, x0:x0 + ZOOM_BOX] = crop


def put_text(image: np.ndarray, text: str, origin: tuple[int, int], color) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLACK, 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def window_closed() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run(folder: Path, out: Path, max_width: int, max_height: int, redo: bool) -> None:
    photos = find_photos(folder)
    if not photos:
        sys.exit(f"No photos found in {folder}")
    corners = load_corners(out)
    print(f"{len(photos)} photos, {sum(p.name in corners for p in photos)} already done. Saving to {out}")

    # Start at the first photo without corners (or the first photo with --redo)
    index = 0 if redo else next((i for i, p in enumerate(photos) if p.name not in corners), len(photos))
    if index == len(photos):
        print("All photos already have corners. Use --redo to check or fix them.")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    while 0 <= index < len(photos):
        path = photos[index]
        photo = cv2.imread(str(path))
        if photo is None:
            print(f"Can't read {path}, skipping")
            index += 1
            continue
        labeler = PhotoLabeler(photo, max_width, max_height, corners.get(path.name))
        cv2.setMouseCallback(WINDOW, labeler.on_mouse)
        done = sum(p.name in corners for p in photos)
        status = f"{index + 1}/{len(photos)} {path.name}  ({done} done)"

        action = None
        while action is None:
            cv2.imshow(WINDOW, labeler.render(status))
            key = cv2.waitKeyEx(20)
            if window_closed():
                action = "quit"
            elif key == -1:
                continue
            elif key in KEY_ENTER:
                if len(labeler.points) == 4:
                    corners[path.name] = labeler.result()
                    save_corners(out, corners)
                    action = "next"
                else:
                    print(f"Click all 4 corners first ({len(labeler.points)}/4)")
            elif key == KEY_ESC:
                action = "quit"
            elif key in KEY_LEFT:
                labeler.nudge(-1, 0)
            elif key in KEY_RIGHT:
                labeler.nudge(1, 0)
            elif key in KEY_UP:
                labeler.nudge(0, -1)
            elif key in KEY_DOWN:
                labeler.nudge(0, 1)
            elif key & 0xFF in (ord("z"), ord("Z")):
                labeler.undo()
            elif key & 0xFF in (ord("s"), ord("S")):
                action = "next"
            elif key & 0xFF in (ord("b"), ord("B")):
                action = "back"

        if action == "quit":
            break
        index += 1 if action == "next" else -1
        index = max(index, 0)

    cv2.destroyAllWindows()
    done = sum(p.name in corners for p in photos)
    print(f"{done}/{len(photos)} photos have corners in {out}")
    if done < len(photos):
        print("Run the same command again to continue.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Click the 4 board corners on your own photos.")
    parser.add_argument("folder", type=Path, help="folder with your photos (subfolders are included)")
    parser.add_argument("--out", type=Path, help="where to save (default: corners.json in the photo folder)")
    parser.add_argument("--max-width", type=int, default=1500, help="largest window width in screen pixels")
    parser.add_argument("--max-height", type=int, default=820, help="largest window height in screen pixels")
    parser.add_argument("--redo", action="store_true", help="start at the first photo, to check or fix corners")
    args = parser.parse_args()
    run(args.folder, args.out or args.folder / "corners.json", args.max_width, args.max_height, args.redo)


if __name__ == "__main__":
    main()
