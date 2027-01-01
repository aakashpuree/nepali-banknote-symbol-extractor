"""Model paths, device selection and lazy model loading.

All inference assets live under ``models/checkpoints`` inside the repository and
are loaded from local files only; nothing is downloaded at runtime.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def models_dir() -> Path:
    env = os.environ.get("NBS_MODELS_DIR")
    return Path(env) if env else REPO_ROOT / "models" / "checkpoints"


NOTE_CLASSIFIER_FILE = "note_classifier.pt"
DIGIT_DETECTOR_FILE = "digit_detector.pt"
DIGIT_CLASSIFIER_FILE = "digit_classifier.pt"

NOTE_CLASSES = ["nepali_front", "nepali_back", "other_banknote", "not_note"]


def resolve_device(prefer: str | None = None) -> str:
    """Return a torch/ultralytics device string ("cuda", "cpu", "0", ...)."""
    prefer = prefer or os.environ.get("NBS_DEVICE", "auto")
    if prefer in ("auto", ""):
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover - torch missing
            return "cpu"
    if prefer == "cuda":
        return "cuda"
    return prefer


def require_model_file(filename: str, models_path: Path | None = None) -> Path:
    path = (models_path or models_dir()) / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train the models with the scripts in scripts/ "
            "or copy the released checkpoints into models/checkpoints/."
        )
    return path


def torch_device_string(device: str) -> str:
    """Convert a device preference into a torch device string."""
    if device in ("cuda", "0"):
        return "cuda"
    return device


_CACHE: dict[str, Any] = {}


def clear_model_cache() -> None:
    _CACHE.clear()
