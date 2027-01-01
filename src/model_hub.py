"""Download and cache YOLO model weights from Hugging Face Hub.

Default Model Registry: Besir1234/chess-recognition-model (public, CC BY-NC-SA 4.0).
Override with env vars HF_MODEL_REPO or LOCAL_MODELS_DIR if needed.
"""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = os.environ.get("HF_MODEL_REPO", "Besir1234/chess-recognition-model")


def get_model_path(filename: str, repo_id: str | None = None) -> Path:
    """Return local path to a model file, downloading from Hugging Face Hub if not present locally."""
    local_dir = Path(os.environ.get("LOCAL_MODELS_DIR", str(ROOT / "models")))
    local_path = local_dir / filename
    if local_path.exists():
        return local_path
    repo = repo_id or DEFAULT_REPO_ID
    downloaded = hf_hub_download(repo_id=repo, filename=filename)
    return Path(downloaded)
