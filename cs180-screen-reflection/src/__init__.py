"""CS180 Final Project: reading screen activity off a face.

Modules:
    config   - load config.yaml
    capture  - record paired (face, screen-thumbnail, app-label) data
    faces    - face detection + crop (mediapipe, haar fallback)
    dataset  - build train/val tensors with a time-based split
    model    - small multi-task CNN (app class + screen reconstruction)
    train    - train the multi-task model
    evaluate - metrics, confusion matrix, reconstruction video
    gaze     - mediapipe iris -> calibrated screen gaze
    timeline - compose predictions + gaze into a navigation video
"""
# --- Windows OpenMP fix ----------------------------------------------------
# torch and mediapipe each bundle an Intel OpenMP runtime (libiomp5md.dll);
# importing both in one process aborts with "OMP: Error #15" unless we allow
# the duplicate. Must be set BEFORE torch/mediapipe import, so it lives here in
# the package __init__ (runs first for every `python -m src.*`).
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_os.environ.setdefault("OMP_NUM_THREADS", str(min(8, _os.cpu_count() or 4)))

# --- console encoding safety ----------------------------------------------
# Window titles (and some filenames) contain characters the legacy Windows
# console codepage (cp1252) can't encode, which would crash print(). Switch the
# error handler to "replace" so such characters show as '?' instead of raising.
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

__all__ = [
    "config", "capture", "faces", "dataset", "model",
    "train", "evaluate", "gaze", "timeline",
]
