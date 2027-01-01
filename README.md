# photo2fen

**Point your phone at a real chessboard and get the position, the best move and the evaluation.**

[Live demo](https://besir1234-photo2fen.hf.space) · [Model weights](https://huggingface.co/Besir1234/chess-recognition-model) · [How it works](#how-it-works) · [Results](#results) · [Limits](#known-limits)

photo2fen reads a photo or live camera view of a physical chessboard, turns it into [FEN](https://en.wikipedia.org/wiki/Forsyth%E2%80%93Edwards_Notation) (the one-line text format chess engines read), and asks Stockfish for the best move.

> The demo runs on a free Hugging Face Space that sleeps when nobody uses it. The first visit may need a restart and a short wait.

| 1. Find the corners | 2. Flatten the board | 3. Find the pieces |
|---|---|---|
| <img src="assets/corners.jpg" width="240" alt="Chessboard photo with its four corners marked"> | <img src="assets/flattened.jpg" width="240" alt="The same board flattened into a square"> | <img src="assets/piece_boxes.jpg" width="240" alt="Chessboard photo with a box around every piece"> |

*The boxes in picture 3 are training labels, shown to explain the idea.*

## What it does

- **Photo mode:** upload a photo, drag the corners if needed, tap a square to fix a piece, and see the best move as an arrow.
- **Live mode:** skips blurry frames, locks a position once several frames agree, follows legal moves, and draws the arrow over the camera view.
- **Any viewing angle:** the board can be photographed from a side or a corner.
- **Safety checks:** impossible positions, such as a missing king, are flagged and not sent to Stockfish.

## How it works

```mermaid
flowchart LR
    A[Photo or<br/>camera frame] --> B[Find 4 corners<br/>YOLO11s-pose]
    B -. unsure .-> C[Classical backup<br/>OpenCV]
    B --> D[Map photo to<br/>8 x 8 board]
    C --> D
    A --> E[Find pieces<br/>YOLO11s, 12 classes]
    D --> F[Put each piece<br/>on its square]
    E --> F
    F --> G[Find a1 and<br/>check position]
    G --> H[FEN]
    H --> I[Stockfish<br/>best move + score]
```

1. **Corners.** A YOLO11s-pose model finds the four corners. If it is unsure, a classical OpenCV detector takes over.
2. **Geometry.** A homography maps the tilted photo onto a flat 8 × 8 board.
3. **Pieces.** A YOLO11s detector finds every piece in the whole photo. The foot of each box, not its middle, decides the square, because tall pieces lean over the squares behind them.
4. **Orientation.** a1 must be a dark square, which leaves two choices. Pawns facing each other on a file decide between them. If there are none, the app asks the user.
5. **Checks and engine.** The position is checked against chess rules, then sent to Stockfish.

## Results

"Perfect boards" means all 64 squares are right. It is a stricter and more useful number than square accuracy.

### Current model

| Test photos | Squares correct | Perfect boards |
|---|---|---|
| Own board, 12 photos | 99.48% (764 / 768) | 8 / 12 |
| ChessReD validation, 330 photos | 99.99% | – |
| Blender renders, 146 images | – | 95.9% |

**How to read these numbers**

- The 12 own-board photos were not used for training, but other photos of the same board were.
- Three model versions were compared on those 12 photos (7, 8 and 4 wrong squares), so 99.48% is probably a little optimistic.
- All ChessReD games use one board and one set of pieces, so this score does not show how the model does on other boards.
- **Accuracy on boards the model has never seen has not been measured yet.** It is the next step.

### Finding the board

A board counts as found when all four corners are within 8.5 px of the truth on a 1024 px photo.

| Method | ChessReD validation (330) | Own board (12 test photos) |
|---|---|---|
| [chesscog](https://github.com/georg-wolflein/chesscog)'s detector, unchanged | 22.7% | not measured |
| Our classical detector | 95.8% | 83.3% |
| YOLO trained on ChessReD only | 100% | not scored; **0% on all 32 own photos** taken at that point |
| **YOLO trained on mixed data (used in the app)** | **99.7%** | **100%** |

The third row is the main lesson of this project: a model with a perfect validation score failed completely on a different board. Adding renders and 16 photos of the new board fixed it for that board.

### Choosing the piece model

Two approaches were compared through the full pipeline on the same photos, using the first version of each model:

| Method | Perfect boards, ChessReD | Perfect boards, renders | Time per photo (CPU) |
|---|---|---|---|
| **Detector on the whole photo** | **99.4%** | **94.5%** | **0.27 s** |
| Classifier on 64 square crops | 79.7% | 59.6% | 0.57 s |

Photo mode takes about 0.8 s from start to finish on a CPU.

## Known limits

- **New boards:** unusual piece designs, colours or lighting may cause mistakes.
- **Hidden pieces:** a tall piece can hide the one behind it. All 4 remaining errors on the own-board test are mix-ups between empty and occupied squares.
- **Side to move:** one photo cannot show whose turn it is, or castling rights. The user picks the side to move.
- **2D diagrams:** screenshots and book diagrams are not supported yet.

## Run it locally

Developed on Windows 11 with Python 3.12. No GPU is needed to run the app.

**1. Install**

```bash
git clone https://github.com/BesircanB/photo2fen.git
cd photo2fen
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`.

**2. Add Stockfish**

- **Windows:** download it from [stockfishchess.org](https://stockfishchess.org/download/) and unzip it into `tools/stockfish/`.
- **Linux:** `sudo apt install stockfish`.
- **Anywhere else:** set the `STOCKFISH_PATH` environment variable to the program file.

Without Stockfish, the app still reads the position but gives no best move.

**3. Start the app**

```bash
python -m src.app.server
```

The first start downloads the two models (about 40 MB) from [Hugging Face](https://huggingface.co/Besir1234/chess-recognition-model). To use your own, put `board_corners.pt` and `pieces_A.pt` in `models/`.

Open `http://127.0.0.1:8000`, or the phone address printed in the terminal (same Wi-Fi). Live camera on a phone needs HTTPS: run `pip install cryptography` once, start with `--https`, and accept the local certificate.

**Or read one photo from the command line:**

```bash
python -m src.photo_to_fen PHOTO.jpg --turn w
```

The scoring and comparison scripts also need `pip install matplotlib pandas`, plus the datasets below.

## Project layout

```
src/
├── app/               FastAPI server, live mode and the web page
├── photo_to_fen.py    the full pipeline: photo in, FEN out
├── board_finder.py    corner finder: YOLO first, classical backup
├── engine.py          Stockfish
├── model_hub.py       uses models/ if present, otherwise downloads the models
├── board_detection/   classical board detector, one file per stage
├── board_squares/     flattening, orientation and square names
├── pieces/            piece rules, position checks, labelling and model comparison
├── board_yolo/        first corner-training scripts
├── own_board/         corner-labelling tool and data split
├── baselines/         chesscog's detector, for comparison
├── dataset/           ChessReD loading and pictures
└── evaluation/        scoring scripts
```

`requirements.txt`, `app.py` and `packages.txt` are what the live Hugging Face Space uses. `Dockerfile` is a second way to run the same app and has not been tested yet.

## Training data

| Source | Used for | License |
|---|---|---|
| [ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f) (the part with corners and boxes) | Training and validation | CC BY-NC-SA 4.0 |
| [chesscog](https://github.com/georg-wolflein/chesscog) Blender renders | Training and validation | MIT |
| Roboflow Chess Pieces | Training | CC0 |
| 56 photos of my own board | 44 for training and checking, 12 for testing | Own photos |

The datasets are not included in this repository.

## Roadmap

- [x] Board and piece recognition
- [x] Web app with photo and live modes
- [x] Public demo and model weights
- [ ] Test on boards the model has never seen
- [ ] Automated tests, CI and a tested Docker image
- [ ] 2D boards: screenshots and book diagrams
- [ ] Experiment tracking, monitoring and a retraining loop

## License

Code: [AGPL-3.0](LICENSE). Model weights: CC BY-NC-SA 4.0, for non-commercial use, because of the ChessReD training data.

## References

- G. Wölflein and O. Arandjelović, "Determining Chess Game State From an Image," *Journal of Imaging*, 7(6):94, 2021. [doi:10.3390/jimaging7060094](https://doi.org/10.3390/jimaging7060094)
- A. Masouris and J. van Gemert, "End-to-End Chess Recognition," *VISAPP*, 2024. [arXiv:2310.04086](https://arxiv.org/abs/2310.04086)

Built by Beşir Can as a computer vision project.
