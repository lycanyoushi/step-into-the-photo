"""Shared helpers for the glasses-reflection experiment.

The screen is mirrored in the front surface of each glasses lens. To study it we
need the lens area at the camera's NATIVE resolution (the 128 px face crop used
by the classifier shrinks each lens to ~25 px), so capture keeps an extra crop:
the "eye band", one box covering both lenses.

Layout on disk (flat, keyed by the same stem as data/frames, so relabelling or
excluding a frame in data/frames never leaves these out of step):

    data/eyes/<stem>.png         native-resolution eye band (lossless)
    data/screens_hi/<stem>.png   screenshot, `capture.screen_hi_width` px wide, true aspect
    data/meta/<session>.jsonl    one row per sample: boxes, eye corners, irises, times
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# MediaPipe FaceLandmarker indices. "A" is the eye on the LEFT of the camera image
# (the subject's right eye), "B" the eye on the right of the image.
A_OUT, A_IN, B_IN, B_OUT = 33, 133, 362, 263
IRIS_A, IRIS_B = 468, 473            # iris centres (present when 478 points are returned)


def eye_band_box(pts: np.ndarray, frame_w: int, frame_h: int, pad_x: float = 0.8,
                 up: float = 1.0, down: float = 1.6) -> tuple[int, int, int, int] | None:
    """Box (x0, y0, x1, y1) in frame pixels that covers both glasses lenses.

    Sized from the eye corners: a lens is roughly 1.7 eye-widths wide and 1.4 tall.
    It is centred a little BELOW the eye line, so the box reaches `down` eye-widths
    below it but only `up` above, and `pad_x` beyond the outer eye corners.
    """
    c = np.asarray([pts[A_OUT], pts[A_IN], pts[B_IN], pts[B_OUT]], np.float64)
    eye_w = 0.5 * (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[3] - c[2]))
    if not np.isfinite(eye_w) or eye_w < 4:
        return None
    cy = float(c[:, 1].mean())
    x0 = int(round(c[:, 0].min() - pad_x * eye_w)); x1 = int(round(c[:, 0].max() + pad_x * eye_w))
    y0 = int(round(cy - up * eye_w)); y1 = int(round(cy + down * eye_w))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame_w, x1), min(frame_h, y1)
    if x1 - x0 < 16 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1


def eye_points(pts: np.ndarray) -> dict:
    """The few landmarks worth keeping per sample, as plain lists (for JSON)."""
    out = {"a_out": pts[A_OUT], "a_in": pts[A_IN], "b_in": pts[B_IN], "b_out": pts[B_OUT]}
    if len(pts) > IRIS_B:
        out["iris_a"] = pts[IRIS_A]; out["iris_b"] = pts[IRIS_B]
    return {k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in out.items()}


def lens_dirs(data_dir: Path) -> tuple[Path, Path, Path]:
    """(eyes, screens_hi, meta) directories under the data directory."""
    return data_dir / "eyes", data_dir / "screens_hi", data_dir / "meta"
