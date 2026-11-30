"""Locate / download MediaPipe Tasks model bundles.

MediaPipe 1.x dropped the legacy `mp.solutions` API; the Tasks API needs a
`.task` / `.tflite` model file on disk. We cache them under outputs/mp_models/
and download on first use if missing (and network is available).
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

from .config import ROOT

ASSET_DIR = ROOT / "outputs" / "mp_models"

MODELS = {
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task",
    "blaze_face_short_range.tflite":
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
}


def ensure(name: str, download: bool = True) -> Path | None:
    """Return the local path to a model, downloading if needed. None on failure."""
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_DIR / name
    if path.exists() and path.stat().st_size > 0:
        return path
    if not download or name not in MODELS:
        return None
    try:
        print(f"[mp_assets] downloading {name} ...")
        urllib.request.urlretrieve(MODELS[name], path)
        return path if path.exists() and path.stat().st_size > 0 else None
    except Exception as e:  # pragma: no cover
        print(f"[mp_assets] could not download {name}: {e}")
        return None


def face_landmarker_path(download: bool = True) -> Path | None:
    return ensure("face_landmarker.task", download=download)


if __name__ == "__main__":
    for n in MODELS:
        p = ensure(n)
        print(f"{n}: {'OK ' + str(p) if p else 'MISSING'}")
