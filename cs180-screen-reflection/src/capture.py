"""Record paired training data: webcam face + screen thumbnail + app label.

For each saved sample (at config `capture.fps`):
  - grab a webcam frame, detect+crop the face  -> data/frames/<label>/<stem>.png
  - grab the screen, downsample to NxN          -> data/screens/<label>/<stem>.png
  - label = the app whose window is in focus     (auto; see winfocus.py)

Both files share a stem so they pair up later. Frames are only saved when the
foreground window matches a configured app AND a face is detected.

Usage
-----
    python -m src.capture                 # record until you press 'q'
    python -m src.capture --seconds 300   # record ~5 min then stop
    python -m src.capture --list-titles   # print window titles, then exit
    python -m src.capture --no-preview    # headless (no cv2 window)

Just use each of your apps normally. Switch apps freely — labeling follows focus.
A live preview shows the detected face box and the current label + per-app counts.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

from .config import load_config
from .faces import FaceCropper
from .lens import eye_band_box, eye_points, lens_dirs
from . import winfocus

try:
    import mss
except Exception as e:  # pragma: no cover
    mss = None
    _MSS_ERR = e


def _grab_screen(sct, monitor_index: int) -> np.ndarray:
    """Return the chosen monitor as a full-resolution BGR image."""
    mon = sct.monitors[monitor_index]
    raw = np.asarray(sct.grab(mon))  # BGRA
    return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)


def _grab_screen_thumb(sct, monitor_index: int, thumb: int) -> np.ndarray:
    """Return an NxN BGR thumbnail of the chosen monitor."""
    return cv2.resize(_grab_screen(sct, monitor_index), (thumb, thumb), interpolation=cv2.INTER_AREA)


def run(seconds: float | None, preview: bool, fps: float | None = None,
        req_w: int | None = None, req_h: int | None = None) -> None:
    cfg = load_config()
    cfg.ensure_dirs()
    if mss is None:
        raise RuntimeError(f"mss failed to import: {_MSS_ERR}")

    cam_idx = int(cfg.get("capture", "camera_index", default=0))
    fps = float(fps if fps is not None else cfg.get("capture", "fps", default=2))
    req_w = int(req_w if req_w is not None else cfg.get("capture", "frame_width", default=1280))
    req_h = int(req_h if req_h is not None else cfg.get("capture", "frame_height", default=720))
    warmup = float(cfg.get("capture", "warmup_seconds", default=2))
    thumb = int(cfg.get("capture", "screen_thumb", default=32))
    monitor = int(cfg.get("capture", "monitor", default=1))
    face_size = int(cfg.get("preprocess", "face_size", default=128))
    detector = cfg.get("preprocess", "detector", default="auto")
    margin = float(cfg.get("preprocess", "margin", default=0.25))
    # Window titles that must never be labelled as an app, even if they also match
    # one (the FaceLight console runs in a Chrome tab, so its title contains
    # "Google Chrome" while the screen shows the console, not a website).
    ignore_titles = [str(s).lower() for s in
                     (cfg.get("capture", "ignore_titles", default=["FaceLight console"]) or [])]

    # Extras for the glasses-reflection experiment (see lens.py): the lens area at
    # the camera's own resolution and a larger screenshot to compare it against.
    save_eyes = bool(cfg.get("capture", "save_eyes", default=True))
    hi_w = int(cfg.get("capture", "screen_hi_width", default=320) or 0)
    eyes_dir, hi_dir, meta_dir = lens_dirs(cfg.frames_dir.parent)
    for d, on in ((eyes_dir, save_eyes), (meta_dir, save_eyes or hi_w), (hi_dir, hi_w)):
        if on:
            d.mkdir(parents=True, exist_ok=True)

    cropper = FaceCropper(detector=detector, size=face_size, margin=margin)
    print(f"[capture] face backend: {cropper.backend}")

    # On Windows, CAP_DSHOW tends to open webcams faster/more reliably.
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {cam_idx}. "
                           f"Try a different capture.camera_index in config.yaml.")
    print(f"[capture] camera delivers {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} (asked for {req_w}x{req_h})")

    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    interval = 1.0 / fps
    counts: Counter[str] = Counter()
    n_saved = 0
    n_eyes = 0
    extras_warned = False
    meta_f = open(meta_dir / f"{session}.jsonl", "a", encoding="utf-8") if (save_eyes or hi_w) else None
    start = time.time()
    next_save = start + warmup
    last_label = None

    print(f"[capture] session={session}  fps={fps}  thumb={thumb}x{thumb}")
    print("[capture] warming up camera... use your apps normally. Press 'q' to stop.")

    with mss.mss() as sct:
        n_mon = len(sct.monitors)
        if monitor >= n_mon:
            print(f"[capture] monitor {monitor} not found (have {n_mon-1}); using 1")
            monitor = 1
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[capture] camera read failed; stopping.")
                    break
                now = time.time()

                title = winfocus.foreground_title()
                label = winfocus.match_label(title, cfg.apps)
                if label is not None and any(s in title.lower() for s in ignore_titles):
                    label = None
                box, pts = cropper.detect(frame)

                # time to save a sample?
                if now >= next_save and now >= start + warmup:
                    next_save += interval
                    if label is not None and box is not None:
                        crop = cropper._crop_from_box(frame, box)
                        if crop is not None:
                            screen_bgr = _grab_screen(sct, monitor)
                            t_screen = time.time()
                            thumb_bgr = cv2.resize(screen_bgr, (thumb, thumb), interpolation=cv2.INTER_AREA)
                            stem = f"{session}_{n_saved:06d}"
                            cv2.imwrite(str(cfg.frames_dir / label / f"{stem}.png"), crop)
                            cv2.imwrite(str(cfg.screens_dir / label / f"{stem}.png"), thumb_bgr)
                            counts[label] += 1
                            n_saved += 1
                            last_label = label
                            # Extras must never interrupt the main recording.
                            try:
                                fh, fw = frame.shape[:2]
                                sh, sw = screen_bgr.shape[:2]
                                row = {"stem": stem, "label_at_capture": label,
                                       "t_frame": round(now, 3), "t_screen": round(t_screen, 3),
                                       "frame_wh": [fw, fh], "screen_wh": [sw, sh],
                                       "face_box": [int(v) for v in box]}
                                if hi_w:
                                    hi = cv2.resize(screen_bgr, (hi_w, max(1, round(hi_w * sh / sw))),
                                                    interpolation=cv2.INTER_AREA)
                                    cv2.imwrite(str(hi_dir / f"{stem}.png"), hi)
                                band = eye_band_box(pts, fw, fh) if (save_eyes and pts is not None) else None
                                if band is not None:
                                    x0, y0, x1, y1 = band
                                    cv2.imwrite(str(eyes_dir / f"{stem}.png"), frame[y0:y1, x0:x1])
                                    row["band"] = list(band)
                                    row.update(eye_points(pts))
                                    n_eyes += 1
                                if meta_f is not None:
                                    meta_f.write(json.dumps(row) + "\n"); meta_f.flush()
                            except Exception as e:
                                if not extras_warned:
                                    print(f"[capture] could not save the eye-band extras ({e}); "
                                          f"the normal recording continues.")
                                    extras_warned = True

                # preview
                if preview:
                    disp = frame.copy()
                    if box is not None:
                        x, y, w, h = box
                        col = (0, 200, 0) if label else (0, 0, 220)
                        cv2.rectangle(disp, (x, y), (x + w, y + h), col, 2)
                    txt = f"focus-label: {label or '(unlisted)'}   saved: {n_saved}"
                    cv2.putText(disp, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(disp, " ".join(f"{k}:{v}" for k, v in counts.items()),
                                (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (200, 255, 200), 2, cv2.LINE_AA)
                    cv2.imshow("capture (press q to stop)", disp)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break

                if seconds is not None and (now - start) >= seconds + warmup:
                    break
        finally:
            cap.release()
            if preview:
                cv2.destroyAllWindows()
            cropper.close()
            if meta_f is not None:
                meta_f.close()

    print(f"\n[capture] done. saved {n_saved} paired samples:")
    for lab in cfg.labels:
        print(f"    {lab:12s} {counts.get(lab, 0)}")
    if save_eyes:
        print(f"[capture] full-resolution eye-band crops: {n_eyes} -> {eyes_dir}")
    if n_saved == 0:
        print("[capture] NOTE: 0 saved. Make sure a listed app is focused and your "
              "face is visible. Check titles with --list-titles.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=None,
                    help="stop after about this many seconds (default: until 'q')")
    ap.add_argument("--no-preview", action="store_true", help="headless, no window")
    ap.add_argument("--fps", type=float, default=None,
                    help="frames saved per second (default: config capture.fps). Use a higher "
                         "value for the glasses-reflection sessions, which stack many frames.")
    ap.add_argument("--width", type=int, default=None, help="camera width to request (default: config)")
    ap.add_argument("--height", type=int, default=None, help="camera height to request (default: config)")
    ap.add_argument("--list-titles", action="store_true",
                    help="print visible window titles and exit")
    args = ap.parse_args()

    if args.list_titles:
        print("Foreground window right now:")
        print("   ", repr(winfocus.foreground_title()))
        print("\nAll visible window titles (copy distinctive words into config.yaml "
              "apps[].match):")
        for t in winfocus.list_visible_titles():
            print("   -", t)
        return

    run(seconds=args.seconds, preview=not args.no_preview, fps=args.fps,
        req_w=args.width, req_h=args.height)


if __name__ == "__main__":
    main()
