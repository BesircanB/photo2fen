"""Step 5a: FastAPI laptop backend for photo2fen.

Run on the laptop:
    python -m src.app.server

Then open http://<laptop-ip>:8000 on your phone (same Wi-Fi).
Models (YOLO corners + YOLO pieces) and Stockfish 19 are loaded once at startup,
so each photo takes ~1 second and the laptop stays cool.
"""
from __future__ import annotations

import argparse
import io
import os
import socket
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from src.app.live import LiveFrameOutput, LiveTracker
from src.app.ssl_cert import ensure_https_cert
from src.board_finder import is_convex, order_clockwise
from src.engine import Analysis, DEFAULT_TIME, StockfishEngine
from src.photo_to_fen import PhotoToFen, Result
from src.pieces.position_check import PositionCheck, check_position, fen_to_pieces

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_SESSIONS = 6         # keep last few photos in memory for instant corner dragging
MAX_IMAGE_SIDE = 1600    # cap huge raw uploads to save RAM and time


@dataclass
class PhotoSession:
    photo: np.ndarray
    boxes: np.ndarray | None
    width: int
    height: int


class AppState:
    def __init__(self) -> None:
        self.reader: PhotoToFen | None = None
        self.engine: StockfishEngine | None = None
        self.engine_error: str | None = None
        self.reader_lock = threading.Lock()
        self.engine_lock = threading.Lock()
        self.sessions: OrderedDict[str, PhotoSession] = OrderedDict()
        self.sessions_lock = threading.Lock()
        self.live_sessions: OrderedDict[str, tuple[LiveTracker, threading.Lock]] = OrderedDict()
        self.live_lock = threading.Lock()

    def startup(self) -> None:
        self.reader = PhotoToFen()
        try:
            self.engine = StockfishEngine()
            self.engine_error = None
        except FileNotFoundError as e:
            self.engine = None
            self.engine_error = str(e)

    def shutdown(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def put_session(self, session: PhotoSession) -> str:
        sid = uuid.uuid4().hex[:12]
        with self.sessions_lock:
            self.sessions[sid] = session
            while len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        return sid

    def get_session(self, sid: str) -> PhotoSession | None:
        with self.sessions_lock:
            session = self.sessions.get(sid)
            if session is not None:
                self.sessions.move_to_end(sid)
            return session

    def get_or_create_live(self, live_id: str | None, turn: str = "w") -> tuple[str, LiveTracker, threading.Lock]:
        with self.live_lock:
            if live_id and live_id in self.live_sessions:
                self.live_sessions.move_to_end(live_id)
                tracker, lock = self.live_sessions[live_id]
                return live_id, tracker, lock
            new_id = live_id or uuid.uuid4().hex[:12]
            tracker = LiveTracker(turn=turn)
            lock = threading.Lock()
            self.live_sessions[new_id] = (tracker, lock)
            while len(self.live_sessions) > MAX_SESSIONS:
                self.live_sessions.popitem(last=False)
            return new_id, tracker, lock


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.startup()
    try:
        yield
    finally:
        state.shutdown()


app = FastAPI(title="photo2fen", lifespan=lifespan)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def decode_uploaded_photo(raw_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG/WebP bytes into an upright BGR numpy array (honouring EXIF rotation)."""
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read image file: {e}")
    w, h = img.size
    if max(w, h) > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / max(w, h)
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
    rgb = np.asarray(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def serialize_check(check: PositionCheck | None) -> dict | None:
    if check is None:
        return None
    return {
        "ok": check.ok,
        "errors": list(check.errors),
        "warnings": list(check.warnings),
        "squares": list(check.squares),
    }


def serialize_analysis(ans: Analysis | None) -> dict | None:
    if ans is None:
        return None
    return {
        "ok": ans.ok,
        "best_move_uci": ans.best_move_uci,
        "best_move_san": ans.best_move_san,
        "from_sq": ans.from_sq,
        "to_sq": ans.to_sq,
        "eval_cp": ans.eval_cp,
        "mate": ans.mate,
        "eval_text": ans.eval_text,
        "turn": ans.turn,
        "seconds": round(ans.seconds, 3),
        "error": ans.error,
    }


def run_engine(fen: str, turn: str, time_limit: float) -> Analysis | None:
    if state.engine is None:
        if state.engine_error:
            return Analysis(ok=False, turn=turn, error=state.engine_error)
        return None
    with state.engine_lock:
        return state.engine.analyse(fen, turn=turn, time_limit=time_limit)


def normalize_corners(corners: np.ndarray | None, width: int, height: int) -> list[list[float]] | None:
    if corners is None:
        return None
    return [[round(float(x) / width, 5), round(float(y) / height, 5)] for x, y in corners]


def build_photo_response(
    session_id: str,
    res: Result,
    width: int,
    height: int,
    turn: str,
    time_limit: float,
    total_start: float,
) -> dict:
    analysis = None
    if res.fen is not None and (res.check is None or res.check.ok):
        analysis = run_engine(res.fen, turn=turn, time_limit=time_limit)
    return {
        "found": res.fen is not None,
        "session_id": session_id,
        "image_width": width,
        "image_height": height,
        "fen": res.fen,
        "sure": res.sure,
        "turn": turn,
        "corners": normalize_corners(res.corners, width, height),
        "pieces": res.pieces,
        "check": serialize_check(res.check),
        "analysis": serialize_analysis(analysis),
        "vision_seconds": round(res.seconds, 3),
        "total_seconds": round(time.perf_counter() - total_start, 3),
    }


class RecheckCornersRequest(BaseModel):
    session_id: str
    corners: list[list[float]] = Field(..., min_length=4, max_length=4)
    turn: Literal["w", "b"] = "w"
    time_limit: float = Field(default=DEFAULT_TIME, ge=0.1, le=2.0)


class AnalyzeFenRequest(BaseModel):
    fen: str
    turn: Literal["w", "b"] = "w"
    time_limit: float = Field(default=DEFAULT_TIME, ge=0.1, le=2.0)


class LiveActionRequest(BaseModel):
    live_id: str
    action: Literal["flip", "turn", "reset"]
    turn: Literal["w", "b"] = "w"
    time_limit: float = Field(default=DEFAULT_TIME, ge=0.1, le=2.0)


@app.get("/")
def index():
    html = STATIC_DIR / "index.html"
    if not html.exists():
        raise HTTPException(status_code=404, detail="Web UI not built yet (src/app/static/index.html missing).")
    return FileResponse(html)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "reader_loaded": state.reader is not None,
        "stockfish_loaded": state.engine is not None,
    }


@app.post("/api/analyze")
async def analyze_photo(
    file: UploadFile = File(...),
    turn: Literal["w", "b"] = Form("w"),
    time_limit: float = Form(DEFAULT_TIME),
):
    if state.reader is None:
        raise HTTPException(status_code=503, detail="Models are still loading.")
    time_limit = max(0.1, min(2.0, float(time_limit)))
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    t0 = time.perf_counter()
    photo = decode_uploaded_photo(raw)
    height, width = photo.shape[:2]

    with state.reader_lock:
        res, boxes = state.reader.read_with_boxes(photo)

    session_id = state.put_session(PhotoSession(photo=photo, boxes=boxes, width=width, height=height))
    return build_photo_response(session_id, res, width, height, turn, time_limit, t0)


@app.post("/api/recheck_corners")
def recheck_corners(req: RecheckCornersRequest):
    if state.reader is None:
        raise HTTPException(status_code=503, detail="Models are still loading.")
    session = state.get_session(req.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Photo session expired. Please upload the photo again.")

    t0 = time.perf_counter()
    pts = np.array([[c[0] * session.width, c[1] * session.height] for c in req.corners], dtype=np.float64)
    pts = order_clockwise(pts)
    if not is_convex(pts):
        raise HTTPException(status_code=400, detail="The 4 corners cross over each other. Drag them into a clean box.")

    with state.reader_lock:
        res, boxes = state.reader.read_with_boxes(session.photo, corners=pts, boxes=session.boxes)
        if session.boxes is None and boxes is not None:
            session.boxes = boxes

    return build_photo_response(req.session_id, res, session.width, session.height, req.turn, req.time_limit, t0)


@app.post("/api/analyze_fen")
def analyze_fen(req: AnalyzeFenRequest):
    t0 = time.perf_counter()
    piece_part = req.fen.strip().split()[0]
    try:
        pieces = fen_to_pieces(piece_part)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {e}")

    check = check_position(pieces)
    analysis = run_engine(piece_part, turn=req.turn, time_limit=req.time_limit) if check.ok else None
    return {
        "fen": piece_part,
        "turn": req.turn,
        "pieces": pieces,
        "check": serialize_check(check),
        "analysis": serialize_analysis(analysis),
        "total_seconds": round(time.perf_counter() - t0, 3),
    }


def serialize_live_output(
    live_id: str,
    out: LiveFrameOutput,
    width: int,
    height: int,
    total_start: float,
) -> dict:
    return {
        "live_id": live_id,
        "status": out.status,
        "hint": out.hint,
        "sharpness": out.sharpness,
        "image_width": width,
        "image_height": height,
        "corners": normalize_corners(out.corners, width, height),
        "arrow": out.arrow,
        "fen": out.locked_fen,
        "pieces": out.locked_pieces,
        "sure": out.sure,
        "turn": out.turn,
        "user_flipped": out.user_flipped,
        "last_move_san": out.last_move_san,
        "streak": out.streak,
        "needed": out.needed,
        "check": serialize_check(out.locked_check),
        "analysis": serialize_analysis(out.locked_analysis),
        "vision_seconds": out.vision_seconds,
        "engine_ran": out.engine_ran,
        "total_seconds": round(time.perf_counter() - total_start, 3),
    }


@app.post("/api/live/frame")
async def live_frame(
    file: UploadFile = File(...),
    live_id: str = Form(""),
    turn: Literal["w", "b"] = Form("w"),
    time_limit: float = Form(DEFAULT_TIME),
):
    if state.reader is None:
        raise HTTPException(status_code=503, detail="Models are still loading.")
    time_limit = max(0.1, min(2.0, float(time_limit)))
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty frame uploaded.")

    t0 = time.perf_counter()
    photo = decode_uploaded_photo(raw)
    height, width = photo.shape[:2]

    lid, tracker, tlock = state.get_or_create_live(live_id.strip() or None, turn=turn)

    def _read(img: np.ndarray) -> Result:
        with state.reader_lock:
            return state.reader.read(img)

    with tlock:
        out = tracker.process_frame(photo, read_fn=_read, run_engine_fn=run_engine, time_limit=time_limit)

    return serialize_live_output(lid, out, width, height, t0)


@app.post("/api/live/action")
def live_action(req: LiveActionRequest):
    t0 = time.perf_counter()
    lid, tracker, tlock = state.get_or_create_live(req.live_id, turn=req.turn)
    with tlock:
        if req.action == "flip":
            tracker.flip(run_engine, time_limit=req.time_limit)
            hint = "Board flipped (remembered for live mode)"
        elif req.action == "turn":
            tracker.set_turn(req.turn, run_engine, time_limit=req.time_limit)
            hint = f"{'White' if tracker.turn == 'w' else 'Black'} to move"
        else:
            tracker.reset()
            hint = "Live tracker reset — show the board"

        return {
            "live_id": lid,
            "hint": hint,
            "fen": tracker.locked_fen,
            "pieces": tracker.locked_pieces,
            "sure": tracker.locked_sure,
            "turn": tracker.turn,
            "user_flipped": tracker.user_flipped,
            "last_move_san": tracker.last_move_san,
            "check": serialize_check(tracker.locked_check),
            "analysis": serialize_analysis(tracker.locked_analysis),
            "total_seconds": round(time.perf_counter() - t0, 3),
        }


def get_lan_ip() -> str:
    """Best-effort local Wi-Fi IP address for opening the app on a phone."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the photo2fen laptop backend.")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0 for Wi-Fi/Docker access)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")), help="Port to bind (default: $PORT or 8000)")
    parser.add_argument("--https", action="store_true", help="Enable local HTTPS (needed for Live camera on phone)")
    args = parser.parse_args()

    lan_ip = get_lan_ip()
    scheme = "https" if args.https else "http"
    ssl_kwargs = {}
    if args.https:
        cert_path, key_path = ensure_https_cert(lan_ip)
        ssl_kwargs = {"ssl_certfile": str(cert_path), "ssl_keyfile": str(key_path)}

    print("\n=== photo2fen server ===")
    print(f"On this laptop : {scheme}://127.0.0.1:{args.port}")
    print(f"On your phone  : {scheme}://{lan_ip}:{args.port}   (same Wi-Fi)")
    if args.https:
        print("First time on phone: tap Advanced -> Proceed to accept the local cert.")
    print("Press Ctrl+C to stop.\n")
    uvicorn.run(app, host=args.host, port=args.port, **ssl_kwargs)


if __name__ == "__main__":
    main()
