"""Compose the 'navigation video': what we can recover about a session, live.

For each webcam frame we overlay:
  - predicted app (temporally smoothed, FaceTell-style label correction)
  - reconstructed screen (Tier-A mean color + Tier-B thumbnail) from the face
  - the estimated gaze point on a schematic screen (if calibrated)
  - the ACTUAL screen thumbnail (ground truth) for honest side-by-side

    python -m src.timeline --seconds 30

Outputs to outputs/figures/:
  navigation.mp4  (and navigation.gif fallback)
  gaze_heatmap.png

This is the honest "reconstruct how they navigate" deliverable: app timeline +
recovered screen appearance + attention path, NOT literal screen pixels.
"""
from __future__ import annotations

import argparse
import time
from collections import deque

import cv2
import numpy as np

from .config import load_config
from .faces import FaceCropper
from .reconstruct import ReconEngine

try:
    import mss
except Exception:
    mss = None

try:
    from .gaze import FaceMeshGaze, load_calibration, apply_map
    _GAZE_OK = True
except Exception:
    _GAZE_OK = False

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None


PANEL = 240  # size of each square panel in the composite


def _up(img_rgb01, size=PANEL):
    img = np.clip(img_rgb01, 0, 1)
    bgr = (img[..., ::-1] * 255).astype(np.uint8)
    return cv2.resize(bgr, (size, size), interpolation=cv2.INTER_NEAREST)


def _label_bar(w, text, color=(40, 40, 40)):
    bar = np.full((34, w, 3), color, np.uint8)
    cv2.putText(bar, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def compose_frame(face_bgr, pred_label, prob, recon_img, mode,
                  actual_thumb, gaze_xy):
    """Build one composite BGR frame.

    recon_img : BGR image from ReconEngine (rendered canonical OR coarse blob)
    mode      : 'render' | 'coarse'
    """
    face_p = cv2.resize(face_bgr, (PANEL, PANEL))
    recon_p = cv2.resize(recon_img, (PANEL, PANEL))
    if actual_thumb is not None:
        act_p = _up(np.transpose(actual_thumb, (1, 2, 0)), PANEL)
    else:
        act_p = np.full((PANEL, PANEL, 3), 30, np.uint8)
    # gaze schematic
    gz = np.full((PANEL, PANEL, 3), 18, np.uint8)
    cv2.rectangle(gz, (10, 10), (PANEL - 10, PANEL - 10), (80, 80, 80), 1)
    if gaze_xy is not None:
        gx = int(10 + gaze_xy[0] * (PANEL - 20))
        gy = int(10 + gaze_xy[1] * (PANEL - 20))
        cv2.circle(gz, (gx, gy), 12, (0, 230, 0), 2)
        cv2.circle(gz, (gx, gy), 3, (0, 230, 0), -1)

    recon_title = "reconstruction: RENDER" if mode == "render" else "reconstruction: coarse"
    recon_color = (20, 90, 20) if mode == "render" else (10, 40, 90)
    row = np.hstack([
        np.vstack([_label_bar(PANEL, "webcam (input)"), face_p]),
        np.vstack([_label_bar(PANEL, recon_title, recon_color), recon_p]),
        np.vstack([_label_bar(PANEL, "actual screen (GT)"), act_p]),
        np.vstack([_label_bar(PANEL, "estimated gaze"), gz]),
    ])
    banner = np.full((46, row.shape[1], 3), (20, 90, 20), np.uint8)
    cv2.putText(banner, f"predicted app: {pred_label}   p={prob:.2f}   [{mode}]",
                (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([banner, row])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--fps", type=float, default=6)
    ap.add_argument("--no-gt", action="store_true", help="don't capture actual screen")
    args = ap.parse_args()

    cfg = load_config()
    eng = ReconEngine(cfg)
    labels, thumb, face_size = eng.labels, eng.thumb, eng.face_size
    nref = sum(len(v) for v in eng.refs.values())
    if nref == 0:
        print("[timeline] no references -> reconstruction panel will be coarse only. "
              "Run `python -m src.references` for recognizable renders.")

    cropper = FaceCropper(detector=cfg.get("preprocess", "detector", default="auto"),
                          size=face_size,
                          margin=float(cfg.get("preprocess", "margin", default=0.25)))

    # gaze (optional)
    gaze, calib = None, None
    if _GAZE_OK:
        calib = load_calibration(cfg)
        if calib is not None:
            try:
                gaze = FaceMeshGaze()
            except Exception:
                gaze = None
    if gaze is None:
        print("[timeline] no gaze calibration -> gaze panel disabled "
              "(run: python -m src.gaze calibrate)")

    cap = cv2.VideoCapture(int(cfg.get("capture", "camera_index", default=0)), cv2.CAP_DSHOW)
    sct = mss.mss() if (mss is not None and not args.no_gt) else None
    monitor = int(cfg.get("capture", "monitor", default=1))

    # temporal smoothing of class probabilities (label correction)
    prob_hist = deque(maxlen=int(max(1, args.fps)) * 3)  # ~3s window
    smooth = float(cfg.get("gaze", "smoothing", default=0.4))
    ema_gaze = None

    frames, gaze_pts = [], []
    interval = 1.0 / args.fps
    t0 = time.time(); next_t = t0
    print(f"[timeline] recording ~{args.seconds}s ... look/navigate normally.")
    while time.time() - t0 < args.seconds:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        if now < next_t:
            continue
        next_t += interval

        box = cropper.detect_box(frame)
        if box is None:
            continue
        face_bgr = cropper._crop_from_box(frame, box)
        probs, mean_rgb, recon_thumb = eng.predict(face_bgr)
        prob_hist.append(probs)
        avg_probs = np.mean(prob_hist, axis=0)   # temporal label correction
        dec = eng.reconstruct(probs=avg_probs, mean_rgb=mean_rgb, thumb=recon_thumb)
        pred_label, prob, mode = dec["app"], dec["conf"], dec["mode"]

        # gaze
        gaze_xy = None
        if gaze is not None:
            f = gaze.feature(frame)
            if f is not None:
                xy = apply_map(calib["W"], f)
                ema_gaze = xy if ema_gaze is None else smooth * ema_gaze + (1 - smooth) * xy
                gaze_xy = ema_gaze
                gaze_pts.append(gaze_xy.copy())

        # ground-truth screen
        actual_thumb = None
        if sct is not None:
            raw = np.asarray(sct.grab(sct.monitors[monitor]))
            gt = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
            gt = cv2.resize(gt, (thumb, thumb), interpolation=cv2.INTER_AREA)
            actual_thumb = np.transpose(cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
                                        .astype(np.float32) / 255.0, (2, 0, 1))

        comp = compose_frame(face_bgr, pred_label, prob, dec["image"], mode,
                             actual_thumb, gaze_xy)
        frames.append(comp)
        cv2.imshow("navigation (ESC to stop)", comp)
        if (cv2.waitKey(1) & 0xFF) == 27:
            break

    cap.release(); cv2.destroyAllWindows(); cropper.close()
    if gaze is not None:
        gaze.close()
    if not frames:
        raise SystemExit("No frames captured (no face detected?). Try again.")

    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    # mp4 via OpenCV (mp4v works without system ffmpeg)
    mp4 = cfg.figures_dir / "navigation.mp4"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()
    # gif fallback (always works)
    if imageio is not None:
        gif = cfg.figures_dir / "navigation.gif"
        imageio.mimsave(gif, [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames],
                        duration=1.0 / args.fps)
        print(f"[timeline] saved {gif}")
    print(f"[timeline] saved {mp4}  ({len(frames)} frames)")

    # gaze heatmap
    if gaze_pts:
        pts = np.array(gaze_pts)
        hm = np.zeros((120, 160), np.float32)
        for x, y in pts:
            hm[int(np.clip(y, 0, 1) * 119), int(np.clip(x, 0, 1) * 159)] += 1
        hm = cv2.GaussianBlur(hm, (0, 0), 4)
        hm = (hm / hm.max() * 255).astype(np.uint8) if hm.max() > 0 else hm.astype(np.uint8)
        hm_col = cv2.applyColorMap(cv2.resize(hm, (640, 480)), cv2.COLORMAP_JET)
        cv2.imwrite(str(cfg.figures_dir / "gaze_heatmap.png"), hm_col)
        print(f"[timeline] saved gaze_heatmap.png ({len(pts)} gaze samples)")


if __name__ == "__main__":
    main()
