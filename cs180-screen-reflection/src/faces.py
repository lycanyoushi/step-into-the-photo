"""Face detection + cropping.

Primary path: MediaPipe Tasks FaceLandmarker (1.x API) -> bbox from landmarks.
Fallback:     OpenCV Haar cascade (ships with cv2, no model download).

The crop is the signal carrier: the screen's light tints the whole face, so we
crop generously (configurable margin) and keep full COLOR — no grayscale, no
histogram equalization, which would destroy the color/brightness cue.
"""
from __future__ import annotations

import cv2
import numpy as np

from .mp_assets import face_landmarker_path

_MP_OK = False
try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    _MP_OK = True
except Exception:  # pragma: no cover
    _MP_OK = False


class FaceCropper:
    """Detect the largest face and return a square color crop.

    detector : "auto" | "mediapipe" | "haar"
    size     : output side length in pixels
    margin   : extra fraction of the box added on every side
    """

    def __init__(self, detector: str = "auto", size: int = 128, margin: float = 0.25):
        self.size = int(size)
        self.margin = float(margin)
        self._landmarker = None
        self.backend = self._init_backend(detector)

    def _init_backend(self, detector: str) -> str:
        want_mp = detector in ("auto", "mediapipe")
        if want_mp and _MP_OK:
            model = face_landmarker_path(download=True)
            if model is not None:
                try:
                    opts = vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(model)),
                        running_mode=vision.RunningMode.IMAGE,
                        num_faces=1, min_face_detection_confidence=0.4)
                    self._landmarker = vision.FaceLandmarker.create_from_options(opts)
                    return "mediapipe"
                except Exception as e:  # pragma: no cover
                    print(f"[faces] mediapipe init failed ({e}); using Haar")
            elif detector == "mediapipe":
                raise RuntimeError("detector=mediapipe but model could not be obtained")
        # Haar fallback
        xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(xml)
        if self._haar.empty():
            raise RuntimeError(f"Could not load Haar cascade at {xml}")
        return "haar"

    # --- detection -------------------------------------------------------
    def detect(self, bgr: np.ndarray):
        """Return (box, pts). `pts` is the [N,2] array of landmark pixel positions
        (478 points incl. irises) with the MediaPipe backend, None with Haar.
        Both are None when no face is found."""
        h, w = bgr.shape[:2]
        if self.backend == "mediapipe":
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect(image)
            if not res.face_landmarks:
                return None, None
            lms = res.face_landmarks[0]
            xs = np.array([p.x for p in lms]) * w
            ys = np.array([p.y for p in lms]) * h
            x0, y0 = float(xs.min()), float(ys.min())
            x1, y1 = float(xs.max()), float(ys.max())
            return (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), np.stack([xs, ys], axis=1)
        else:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                minSize=(80, 80))
            if len(faces) == 0:
                return None, None
            x, y, bw, bh = max(faces, key=lambda b: b[2] * b[3])
            return (int(x), int(y), int(bw), int(bh)), None

    def detect_box(self, bgr: np.ndarray) -> tuple[int, int, int, int] | None:
        return self.detect(bgr)[0]

    def crop(self, bgr: np.ndarray) -> np.ndarray | None:
        box = self.detect_box(bgr)
        if box is None:
            return None
        return self._crop_from_box(bgr, box)

    def _crop_from_box(self, bgr: np.ndarray, box: tuple[int, int, int, int]):
        h, w = bgr.shape[:2]
        x, y, bw, bh = box
        cx, cy = x + bw / 2.0, y + bh / 2.0
        side = max(bw, bh) * (1.0 + 2 * self.margin)
        half = side / 2.0
        x0 = int(round(cx - half)); y0 = int(round(cy - half))
        x1 = int(round(cx + half)); y1 = int(round(cy + half))
        pad_l = max(0, -x0); pad_t = max(0, -y0)
        pad_r = max(0, x1 - w); pad_b = max(0, y1 - h)
        if pad_l or pad_t or pad_r or pad_b:
            bgr = cv2.copyMakeBorder(bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)
            x0 += pad_l; x1 += pad_l; y0 += pad_t; y1 += pad_t
        crop = bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        return cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()


def face_to_tensor(crop_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 -> float32 CHW in [0,1], RGB order (for torch)."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))


if __name__ == "__main__":
    print("mediapipe available:", _MP_OK)
    fc = FaceCropper(detector="auto", size=128)
    print("backend:", fc.backend)
    dummy = np.full((480, 640, 3), 90, np.uint8)
    print("crop on blank frame (expect None):", fc.crop(dummy) is None)
    fc.close()
