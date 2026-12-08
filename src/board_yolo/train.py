"""Train YOLO-pose to find board corners, gently: a small model, and pauses when the GPU gets warm.

    python -m src.board_yolo.make_dataset     # once: writes the labels
    python -m src.board_yolo.train            # trains on the GPU, roughly 2.5-4 hours with the cooling pauses

Starts from yolo11n-pose (trained on human body keypoints) and teaches it to find board corners.
Every ~25 training steps it reads the GPU temperature: above --max-temp it pauses until the GPU has
cooled to --resume-temp. After every epoch it rests for --rest seconds.
The best model is saved to outputs/board_yolo/train/weights/best.pt. Press Ctrl+C to stop at any time.
"""
import argparse
import subprocess
import time

from ultralytics import YOLO

from src.dataset.chessred import ROOT

DATA_YAML = ROOT / "data" / "yolo_board" / "board.yaml"
RUNS = ROOT / "outputs" / "board_yolo"


def gpu_temperature() -> int | None:
    """The GPU temperature in degrees C, read with nvidia-smi (None if it can't be read)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def add_cooling(model: YOLO, max_temp: int, resume_temp: int, rest_seconds: int) -> None:
    """Pause training when the GPU is too warm, and rest after every epoch."""
    steps = {"n": 0}

    def check_temperature(trainer) -> None:
        steps["n"] += 1
        if steps["n"] % 25:
            return
        temperature = gpu_temperature()
        if temperature is not None and temperature >= max_temp:
            print(f"\n[cooling] GPU at {temperature} C (limit {max_temp} C): pausing...", flush=True)
            while (temperature := gpu_temperature()) is not None and temperature > resume_temp:
                time.sleep(5)
            print(f"[cooling] GPU at {temperature} C: continuing", flush=True)

    def rest(trainer) -> None:
        print(f"\n[cooling] resting {rest_seconds} s after the epoch (GPU at {gpu_temperature()} C)", flush=True)
        time.sleep(rest_seconds)

    model.add_callback("on_train_batch_end", check_temperature)
    model.add_callback("on_train_epoch_end", rest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO-pose on ChessReD2K board corners.")
    parser.add_argument("--model", default="yolo11n-pose.pt", help="starting model (n = lightest, s, m)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4, help="photos per training step")
    parser.add_argument("--workers", type=int, default=2, help="helpers loading photos (less = less CPU and RAM)")
    parser.add_argument("--max-temp", type=int, default=75, help="pause above this GPU temperature (C)")
    parser.add_argument("--resume-temp", type=int, default=65, help="continue once cooled to this (C)")
    parser.add_argument("--rest", type=int, default=30, help="seconds to rest after every epoch")
    parser.add_argument("--name", default="train")
    args = parser.parse_args()

    model = YOLO(args.model)
    add_cooling(model, args.max_temp, args.resume_temp, args.rest)
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=20,          # stop if val hasn't improved for 20 epochs
        project=str(RUNS),
        name=args.name,
        exist_ok=True,
        seed=0,
        # Augmentation: random changes to each training photo, so 1,442 photos act like many more
        fliplr=0.5,           # mirroring is fine now: corners have no names
        degrees=10.0,         # rotate up to 10 degrees
        translate=0.1,        # shift up to 10%
        scale=0.3,            # zoom in/out up to 30%
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,   # color and brightness changes
        mosaic=1.0,           # sometimes combine 4 photos into one
        close_mosaic=10,      # ...but not in the last 10 epochs
    )


if __name__ == "__main__":
    main()
