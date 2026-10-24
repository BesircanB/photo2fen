"""Interactive viewer: move sliders and see each board detection stage change.

    python -m src.board_detection.viewer                 # ChessReD2K val photos
    python -m src.board_detection.viewer --split train

Two windows open:
  "Controls"  sliders: which photo, which stage, and every setting of the detector
  "Stage"     the chosen stage drawn on the chosen photo, with the result underneath

Keys (click the "Stage" window first):
  n / p   next / previous photo        1-8   jump to a stage
  r       reset all settings           s     save a screenshot to outputs/viewer/
  q, Esc  quit
"""
import argparse
import time
from dataclasses import asdict

import cv2
import numpy as np

from src.board_detection import draw
from src.board_detection.edges import clean_up, find_edges
from src.board_detection.lines import find_lines
from src.board_detection.pipeline import StageResults, run_pipeline
from src.board_detection.settings import Settings
from src.dataset.chessred import ROOT, photo_ids, read_photo, true_corners
from src.evaluation.evaluate_corners import THRESHOLD_PX, corner_errors

CONTROLS, VIEW = "Controls", "Stage"
VIEW_SIZE = 800
FONT = cv2.FONT_HERSHEY_SIMPLEX

STAGE_NAMES = ["0 photo", "1 clean up (CLAHE + blur)", "2 edges (Canny)", "3 lines (Hough)", "4 two directions",
               "5 vanishing points", "6 grid fit", "7 result"]

# Slider name -> (Settings field, slider max, slider value -> setting value, setting value -> slider value)
# Sliders only hold whole numbers, so some settings are stored x10 or x100.
SLIDERS = {
    "CLAHE strength x10": ("clahe_clip", 80, lambda v: max(v, 1) / 10, lambda x: int(x * 10)),
    "blur size (2k+1)": ("blur", 7, lambda v: 2 * v + 1, lambda x: (x - 1) // 2),
    "edge percentile": ("edge_percentile", 99, lambda v: float(max(v, 50)), int),
    "Hough votes": ("hough_votes", 300, lambda v: max(v, 20), int),
    "max lines": ("max_lines", 400, lambda v: max(v, 10), int),
    "vanishing pt deg x10": ("vp_degrees", 60, lambda v: max(v, 2) / 10, lambda x: int(x * 10)),
    "grid tolerance x100": ("grid_tolerance", 30, lambda v: max(v, 2) / 100, lambda x: int(round(x * 100))),
    "RANSAC tries": ("ransac_tries", 2000, lambda v: max(v, 50), int),
}


def read_settings() -> Settings:
    s = Settings()
    for name, (field, _, to_setting, _) in SLIDERS.items():
        setattr(s, field, to_setting(cv2.getTrackbarPos(name, CONTROLS)))
    return s


def reset_sliders() -> None:
    default = Settings()
    for name, (field, _, _, to_slider) in SLIDERS.items():
        cv2.setTrackbarPos(name, CONTROLS, to_slider(getattr(default, field)))


def compute(img: np.ndarray, stage: int, s: Settings) -> tuple[StageResults, float]:
    """Run only as far as the stage needs: stages 0-3 are fast, 4-7 need the whole pipeline."""
    start = time.perf_counter()
    if stage <= 3:
        r = StageResults()
        r.gray = clean_up(img, s)
        r.edges = find_edges(r.gray, s)
        r.lines = find_lines(r.edges, s)
    else:
        r = run_pipeline(img, s)
    return r, time.perf_counter() - start


def render(img: np.ndarray, r: StageResults, stage: int, truth: np.ndarray, photo_id: int,
           index: int, total: int, seconds: float) -> np.ndarray:
    """The chosen stage, big, with an info band underneath."""
    if stage == 0:
        picture = img.copy()
    elif stage == 7:
        picture = draw.stage_7_result(img, r, truth)
    else:
        picture = draw.STAGES[stage - 1][1](img, r)
    picture = cv2.resize(picture, (VIEW_SIZE, VIEW_SIZE))
    draw.title(picture, STAGE_NAMES[stage], 0.8)

    info = [f"photo {index + 1}/{total} (id {photo_id})   stage {stage}   computed in {seconds:.2f} s"]
    if r.lines is not None:
        counts = f"lines: {len(r.lines)}"
        if r.directions is not None:
            counts += f"   directions: {len(r.directions[0])} + {len(r.directions[1])}"
        if r.line_sets[0] or r.line_sets[1]:
            counts += "   vanishing-point groups: " + " | ".join(
                "+".join(str(len(g)) for g in sets) for sets in r.line_sets)
        info.append(counts)
    if stage >= 4:
        if r.corners is None:
            info.append(f"RESULT: no board found (stopped at: {r.stopped_at})")
        else:
            worst = corner_errors(r.corners, truth).max()
            verdict = "FOUND" if worst <= THRESHOLD_PX else "MISSED"
            info.append(f"RESULT: {verdict}   worst corner {worst:.1f} px (limit {THRESHOLD_PX:.1f})"
                        f"   board score {r.window[2]:.2f}")
    else:
        info.append("stages 4-7 run the full detector (slower); stages 0-3 update instantly")
    info.append("keys: n/p photo   1-8 stage   r reset   s screenshot   q quit")

    band = np.full((30 * len(info) + 14, VIEW_SIZE, 3), 30, np.uint8)
    for k, text in enumerate(info):
        color = (255, 255, 255)
        if text.startswith("RESULT: FOUND"):
            color = (80, 220, 80)
        elif text.startswith("RESULT"):
            color = (80, 80, 255)
        cv2.putText(band, text, (12, 28 + 30 * k), FONT, 0.55, color, 1, cv2.LINE_AA)
    return np.vstack([picture, band])


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive board detection viewer.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    args = parser.parse_args()

    ids = photo_ids(args.split)
    truth = true_corners(args.split)
    out_dir = ROOT / "outputs" / "viewer"

    cv2.namedWindow(CONTROLS, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS, 520, 520)
    cv2.namedWindow(VIEW, cv2.WINDOW_AUTOSIZE)
    nothing = lambda _: None
    cv2.createTrackbar("photo", CONTROLS, 0, len(ids) - 1, nothing)
    cv2.createTrackbar("stage", CONTROLS, 7, 7, nothing)
    for name, (_, maximum, _, _) in SLIDERS.items():
        cv2.createTrackbar(name, CONTROLS, 0, maximum, nothing)
    reset_sliders()

    shown_key, img, cache = None, None, {}
    while True:
        index = cv2.getTrackbarPos("photo", CONTROLS)
        stage = cv2.getTrackbarPos("stage", CONTROLS)
        s = read_settings()
        key = (index, stage >= 4, tuple(asdict(s).values()))
        if key != shown_key or stage != cache.get("stage"):
            if key != shown_key:
                img = read_photo(ids[index])
                cache["result"], cache["seconds"] = compute(img, stage, s)
                shown_key = key
            cache["stage"] = stage
            cache["frame"] = render(img, cache["result"], stage, truth[ids[index]], ids[index],
                                    index, len(ids), cache["seconds"])
            cv2.imshow(VIEW, cache["frame"])

        pressed = cv2.waitKey(50) & 0xFF
        if pressed in (ord("q"), 27) or cv2.getWindowProperty(VIEW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if pressed == ord("n"):
            cv2.setTrackbarPos("photo", CONTROLS, min(index + 1, len(ids) - 1))
        elif pressed == ord("p"):
            cv2.setTrackbarPos("photo", CONTROLS, max(index - 1, 0))
        elif ord("1") <= pressed <= ord("8"):
            cv2.setTrackbarPos("stage", CONTROLS, pressed - ord("1"))
        elif pressed == ord("r"):
            reset_sliders()
        elif pressed == ord("s"):
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"photo{ids[index]}_stage{stage}.jpg"
            cv2.imwrite(str(path), cache["frame"])
            print("saved", path)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
