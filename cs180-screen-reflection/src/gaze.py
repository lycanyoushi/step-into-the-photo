"""Webcam gaze estimation via MediaPipe FaceMesh iris landmarks.

Pipeline: FaceMesh (refine_landmarks=True) gives iris centers + eye corners.
We turn those into a small, head-pose-robust feature (iris position *within*
each eye box, plus eye-opening), then a 9-point calibration fits a quadratic
map  feature -> (screen_x, screen_y) in [0,1].

    python -m src.gaze calibrate     # 9-dot calibration, saves outputs/calibration.json
    python -m src.gaze test          # live dot showing where you're looking

Calibration is per-session (head position matters). Re-run if you move a lot.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .config import load_config
from .mp_assets import face_landmarker_path

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    _MP_OK = True
except Exception:
    _MP_OK = False

# FaceLandmarker returns 478 landmarks; iris indices 468-477 require the refined
# model (the face_landmarker.task bundle includes them).
L_IRIS = list(range(468, 473))   # left iris (5 pts)
R_IRIS = list(range(473, 478))   # right iris
L_EYE = dict(left=33, right=133, top=159, bot=145)
R_EYE = dict(left=362, right=263, top=386, bot=374)


class FaceMeshGaze:
    """Extracts a gaze feature vector from a BGR frame (MediaPipe Tasks API)."""

    def __init__(self):
        if not _MP_OK:
            raise RuntimeError("mediapipe is required for gaze. pip install mediapipe")
        model = face_landmarker_path(download=True)
        if model is None:
            raise RuntimeError("face_landmarker.task unavailable (download failed)")
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1, min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5)
        self.mesh = vision.FaceLandmarker.create_from_options(opts)

    @staticmethod
    def _pt(lms, idx, w, h):
        return np.array([lms[idx].x * w, lms[idx].y * h], np.float32)

    def feature(self, bgr) -> np.ndarray | None:
        """Return a 6-dim gaze feature, or None if no face.

        Features = [lx, ly, rx, ry, l_open, r_open] where (lx,ly)/(rx,ry) are the
        iris center position *inside* the eye box in [0,1], invariant to where
        the face sits in the frame.
        """
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.mesh.detect(image)
        if not res.face_landmarks:
            return None
        lms = res.face_landmarks[0]

        def eye_feat(eye, iris_idx):
            left = self._pt(lms, eye["left"], w, h)
            right = self._pt(lms, eye["right"], w, h)
            top = self._pt(lms, eye["top"], w, h)
            bot = self._pt(lms, eye["bot"], w, h)
            iris = np.mean([self._pt(lms, i, w, h) for i in iris_idx], axis=0)
            ew = np.linalg.norm(right - left) + 1e-6
            eh = np.linalg.norm(bot - top) + 1e-6
            # project iris onto horizontal (left->right) and vertical (top->bot) axes
            hx = np.dot(iris - left, (right - left) / ew) / ew
            vy = np.dot(iris - top, (bot - top) / eh) / eh
            opening = eh / ew
            return hx, vy, opening

        lx, ly, lo = eye_feat(L_EYE, L_IRIS)
        rx, ry, ro = eye_feat(R_EYE, R_IRIS)
        return np.array([lx, ly, rx, ry, lo, ro], np.float32)

    def close(self):
        self.mesh.close()


# --- calibration: fit quadratic map feature(6) -> screen(2) ----------------
def _design(F: np.ndarray) -> np.ndarray:
    """Quadratic feature expansion with bias: [1, f, f^2]."""
    return np.concatenate([np.ones((len(F), 1)), F, F ** 2], axis=1)


def fit_map(feats: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Ridge-regress screen targets on expanded features. Returns weights."""
    X = _design(feats)
    lam = 1e-2
    A = X.T @ X + lam * np.eye(X.shape[1])
    W = np.linalg.solve(A, X.T @ targets)   # [D,2]
    return W


def apply_map(W: np.ndarray, feat: np.ndarray) -> np.ndarray:
    xy = _design(feat.reshape(1, -1)) @ W
    return np.clip(xy.ravel(), 0.0, 1.0)


def _calib_points(n: int) -> list[tuple[float, float]]:
    # 3x3 grid (or nearest)
    side = int(round(n ** 0.5))
    pts = [((c + 0.5) / side, (r + 0.5) / side)
           for r in range(side) for c in range(side)]
    return pts


def calibrate() -> None:
    cfg = load_config()
    gaze = FaceMeshGaze()
    n = int(cfg.get("gaze", "calib_points", default=9))
    pts = _calib_points(n)

    cap = cv2.VideoCapture(int(cfg.get("capture", "camera_index", default=0)), cv2.CAP_DSHOW)
    win = "calibration (follow the dot; look at it, press SPACE)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    sw = int(cv2.getWindowImageRect(win)[2]) or 1280
    sh = int(cv2.getWindowImageRect(win)[3]) or 720

    feats, targets = [], []
    for (px, py) in pts:
        collected = []
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            canvas = np.zeros((sh, sw, 3), np.uint8)
            cx, cy = int(px * sw), int(py * sh)
            cv2.circle(canvas, (cx, cy), 18, (0, 0, 255), -1)
            cv2.circle(canvas, (cx, cy), 6, (255, 255, 255), -1)
            cv2.putText(canvas, f"look at the dot, press SPACE  ({len(feats)+1}/{len(pts)})",
                        (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
            cv2.imshow(win, canvas)
            k = cv2.waitKey(1) & 0xFF
            f = gaze.feature(frame)
            if k == ord(" ") and f is not None:
                # average a few frames for stability
                collected = [f]
                for _ in range(8):
                    ok, fr = cap.read()
                    ff = gaze.feature(fr) if ok else None
                    if ff is not None:
                        collected.append(ff)
                feats.append(np.mean(collected, axis=0)); targets.append([px, py])
                break
            if k == 27:  # ESC aborts
                cap.release(); cv2.destroyAllWindows(); gaze.close(); return

    cap.release(); cv2.destroyAllWindows(); gaze.close()
    W = fit_map(np.array(feats, np.float32), np.array(targets, np.float32))

    # training residual (sanity)
    pred = np.array([apply_map(W, f) for f in feats])
    rmse = float(np.sqrt(np.mean((pred - np.array(targets)) ** 2)))
    out_path = cfg.models_dir.parent / "calibration.json"  # outputs/calibration.json
    with open(out_path, "w") as f:
        json.dump({"W": W.tolist(), "rmse": rmse,
                   "screen": [sw, sh], "n_points": len(pts)}, f, indent=2)
    print(f"calibration saved -> {out_path}  (train rmse={rmse:.3f} of screen)")


def load_calibration(cfg):
    path = cfg.models_dir.parent / "calibration.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    d["W"] = np.array(d["W"], np.float32)
    return d


def test_live() -> None:
    cfg = load_config()
    calib = load_calibration(cfg)
    if calib is None:
        raise SystemExit("No calibration found. Run: python -m src.gaze calibrate")
    gaze = FaceMeshGaze()
    W = calib["W"]
    cap = cv2.VideoCapture(int(cfg.get("capture", "camera_index", default=0)), cv2.CAP_DSHOW)
    win = "gaze test (ESC to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    sw, sh = calib["screen"]
    smooth = float(cfg.get("gaze", "smoothing", default=0.4))
    ema = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        f = gaze.feature(frame)
        canvas = np.zeros((sh, sw, 3), np.uint8)
        if f is not None:
            xy = apply_map(W, f)
            ema = xy if ema is None else (smooth * ema + (1 - smooth) * xy)
            cx, cy = int(ema[0] * sw), int(ema[1] * sh)
            cv2.circle(canvas, (cx, cy), 22, (0, 255, 0), 3)
            cv2.circle(canvas, (cx, cy), 4, (0, 255, 0), -1)
        cv2.imshow(win, canvas)
        if (cv2.waitKey(1) & 0xFF) == 27:
            break
    cap.release(); cv2.destroyAllWindows(); gaze.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["calibrate", "test"])
    args = ap.parse_args()
    if args.mode == "calibrate":
        calibrate()
    else:
        test_live()


if __name__ == "__main__":
    main()
