# photo2fen

Turn a photo of a real chessboard into its position in [FEN](https://en.wikipedia.org/wiki/Forsyth%E2%80%93Edwards_Notation), the one-line text format chess engines read.

```
photo of a board  →  find the board  →  straighten it  →  cut 64 squares  →  classify each square  →  FEN
```

This is an image processing course project. The board is found with classical computer vision (edges, lines, homography), and each square is classified with a small neural network.

> **Status:** work in progress. Data loading and label visualization are done; board detection is next. See [Roadmap](#roadmap).

## Why this project

Two published systems solve this problem in different ways, and each has gaps:

| | [chesscog](https://github.com/georg-wolflein/chesscog) (Wölflein & Arandjelović, 2021) | [End-to-End Chess Recognition](https://github.com/ThanosM97/end-to-end-chess-recognition) (Masouris & van Gemert, 2024) |
|---|---|---|
| Approach | Find the board, then classify each square | One large network reads the whole photo |
| Training data | Synthetic 3D renders | Real photos (ChessReD) |
| Main limitation | Keeps only lines within 30° of horizontal/vertical, so photos taken from a corner of the board fail; fixed edge thresholds; only supports photos from white's or black's side | Must learn board position and orientation on its own; 15.26% of test boards fully correct |

This project keeps the "find the board first" pipeline but aims to fix its weak points:

- **Any viewing angle:** group grid lines into their two main directions at any angle, instead of assuming horizontal and vertical.
- **Robust to lighting:** contrast enhancement (CLAHE) and image-adaptive edge thresholds.
- **Trained on real photos**, with the board orientation taken from the labels.
- **More training data:** use the detector to find corners on the 8,722 photos that have no corner labels (pseudo-labeling).
- **Sanity checks** on the output (one king per side, no pawns on the first or last rank).
- **Same benchmark and metric** as the end-to-end paper, so results compare directly.

## Dataset

[ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f): 10,800 real smartphone photos from 100 games (one photo per move), taken with an iPhone 12, a Huawei P40 Pro and a Samsung Galaxy S8. License: CC BY-NC-SA 4.0.

- Every photo has the piece on each square.
- 2,078 photos from 20 games (**ChessReD2K**) also have the 4 board corners and a box around each piece.
- Splits are by game, so test boards are never seen in training: train 6,479 / val 2,192 / test 2,129 photos (ChessReD2K: 1,442 / 330 / 306).

The dataset is not included in this repository. To set it up:

1. Download `annotations.json` from the [ChessReD page](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f).
2. Download the images. The official `chessred.zip` is large (24.6 GB) and the server can be slow; the authors also provide the same photos resized to 1024 × 1024 (2.3 GB), linked in their [repository README](https://github.com/ThanosM97/end-to-end-chess-recognition#image-preprocessing). This project uses the 1024 × 1024 version.
3. Arrange them like this:

```
data/chessred/
├── annotations.json
└── images/
    ├── 0/G000_IMG000.jpg
    ├── ...
    └── 99/G099_IMG099.jpg
```

Label coordinates are in original-photo pixels (3072 px for the Huawei, 3024 px for the iPhone and Samsung), so the code scales each photo by `1024 / width`.

## Setup

Python 3.12 and an NVIDIA GPU are recommended (training was tested on an RTX 4050, 6 GB).

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install opencv-python numpy matplotlib python-chess gradio pandas scikit-learn tqdm
```

## Usage

Run every command from the project folder. Scripts are run as modules (`python -m src....`).

**Check the dataset.** Draw the labels on a few test photos, and show the first photo of every game:

```bash
python -m src.dataset.visualize_annotations
python -m src.dataset.show_games
```

**Find the board.** Run our detector on the ChessReD2K val photos (`--limit 40` for a quick try, `--debug 6` to also save a picture of every stage, `--set hough_votes=150` to try a different setting):

```bash
python -m src.board_detection.detect_board --split val
```

**Explore the stages interactively.** A window with sliders for the photo, the stage and every setting; the picture updates as you move them:

```bash
python -m src.board_detection.viewer
```

**Run chesscog's detector** on the same photos, for comparison. It needs chesscog cloned into `refs/chesscog`; its code runs unchanged.

```bash
python -m src.baselines.run_chesscog_detector --split val
```

**Score and compare.** A board counts as found when all 4 corners are within 8.5 px of the truth (chesscog's own 10 px rule, scaled from 1,200 px to our 1,024 px images):

```bash
python -m src.evaluation.evaluate_corners outputs/chesscog/val_corners.json outputs/classical/val_corners.json --split val --plot outputs/val_compare.png
python -m src.evaluation.show_corner_predictions outputs/classical/val_corners.json --split val
python -m src.evaluation.check_scoring
```

## Results so far

Board corner detection on ChessReD2K val (same photos, same scoring):

| Method | Boards found |
|---|---|
| chesscog's detector | 22.7% (330 photos); 87.5% on boards within 15° of straight, 8.0% on boards turned more than 30° |
| ours (work in progress) | 47.5% (first 40 photos) |

## Roadmap

- [x] Load ChessReD and visualize its annotations
- [x] Scoring script, and chesscog's detector as a baseline
- [ ] Board detection: Canny edges, Hough lines, line grouping at any angle, vanishing points, RANSAC grid fit (first version working; tuning next)
- [ ] Perspective warp and 64 square crops
- [ ] Two classifiers: empty / occupied, then which piece
- [ ] Evaluation on the ChessReD test set and FEN output with sanity checks
- [ ] End-to-end script and a Gradio demo page
- [ ] Tests on new photos and the final report

## Project layout

```
src/                         code (the only folder in this repository)
├── dataset/                 load ChessReD photos and labels, look at them
├── board_detection/         our board detector, one file per stage
│   ├── edges.py             1-2. clean up (gray + CLAHE + blur), then Canny edges
│   ├── lines.py             3. Hough lines
│   ├── directions.py        4. split lines into the board's two directions, at any angle
│   ├── vanishing.py         5. keep lines that meet at a vanishing point (RANSAC)
│   ├── grid.py              6. fit a regular grid (RANSAC + homography)
│   ├── board_check.py       7. choose the 8 x 8 board, refine its corners
│   ├── pipeline.py          runs stages 1-7
│   ├── viewer.py            interactive window with sliders for every stage
│   └── detect_board.py      command to run it on a split
├── baselines/               other methods, run unchanged for comparison (chesscog)
└── evaluation/              scoring, and pictures of predicted vs true corners
data/chessred/               dataset, downloaded separately
outputs/                     images and results produced by the code
```

## References

- G. Wölflein and O. Arandjelović, "Determining Chess Game State From an Image," *Journal of Imaging*, 7(6):94, 2021. [doi:10.3390/jimaging7060094](https://doi.org/10.3390/jimaging7060094)
- A. Masouris and J. van Gemert, "End-to-End Chess Recognition," *VISAPP*, 2024. [arXiv:2310.04086](https://arxiv.org/abs/2310.04086)
