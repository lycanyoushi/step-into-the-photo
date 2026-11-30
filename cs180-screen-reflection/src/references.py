"""Build the canonical-screenshot reference library for identify-then-render.

These are REAL, higher-res screenshots of each app (not the 32x32 regression
target). At reconstruction time the gate identifies the app from the face, then
renders the best-matching reference tinted to the recovered lighting. This is
what makes the reconstruction recognizable in the closed-world setting.

    python -m src.references            # auto: periodic snapshots while you navigate
    python -m src.references --manual   # press SPACE to snapshot the focused app
    python -m src.references --list     # show how many references each app has

Snapshots are auto-labeled by the foreground window (same as capture.py) and
de-duplicated so you collect DISTINCT screen states, not near-identical frames.
Aim for a handful of representative states per app (home, a scrolled view, a
menu, a different page, ...).
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import cv2
import numpy as np

from .config import load_config
from . import winfocus

try:
    import mss
except Exception as e:  # pragma: no cover
    mss = None
    _MSS_ERR = e

REF_MAX_SIDE = 480  # store references downscaled so the library stays small


def _grab_fullscreen(sct, monitor_index: int) -> np.ndarray:
    mon = sct.monitors[monitor_index]
    raw = np.asarray(sct.grab(mon))
    bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    h, w = bgr.shape[:2]
    scale = REF_MAX_SIDE / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return bgr


def _distinct(img: np.ndarray, prev: np.ndarray | None, thresh: float = 12.0) -> bool:
    """True if img differs enough from prev (mean abs diff on a 32x32 proxy)."""
    if prev is None:
        return True
    a = cv2.resize(img, (32, 32)).astype(np.float32)
    b = cv2.resize(prev, (32, 32)).astype(np.float32)
    return float(np.mean(np.abs(a - b))) > thresh


def _counts(cfg) -> dict[str, int]:
    out = {}
    for lab in cfg.labels:
        d = cfg.references_dir / lab
        out[lab] = len(list(d.glob("*.png"))) if d.exists() else 0
    return out


def run(manual: bool, interval: float) -> None:
    cfg = load_config()
    cfg.ensure_dirs()
    if mss is None:
        raise RuntimeError(f"mss failed to import: {_MSS_ERR}")
    cap_target = int(cfg.get("reconstruct", "references_per_app", default=6))
    monitor = int(cfg.get("capture", "monitor", default=1))

    counts = _counts(cfg)
    last_saved: dict[str, np.ndarray] = {}
    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"[references] target {cap_target}/app. current: {counts}")
    print("[references] navigate each app to DIFFERENT states. "
          + ("press SPACE to snapshot, q to quit." if manual
             else "auto-snapshotting distinct states; q to quit."))

    win = "references (SPACE=snap, q=quit)"
    next_t = time.time() + interval
    with mss.mss() as sct:
        if monitor >= len(sct.monitors):
            monitor = 1
        while True:
            title = winfocus.foreground_title()
            label = winfocus.match_label(title, cfg.apps)
            shot = _grab_fullscreen(sct, monitor)

            # status overlay (shown in a small preview window)
            disp = shot.copy()
            cv2.putText(disp, f"focus: {label or '(unlisted)'}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(disp, "  ".join(f"{k}:{counts[k]}/{cap_target}" for k in cfg.labels),
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 2)
            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF

            take = False
            if manual:
                take = (key == ord(" "))
            else:
                if time.time() >= next_t:
                    next_t = time.time() + interval
                    take = True

            if take and label is not None and counts[label] < cap_target:
                if _distinct(shot, last_saved.get(label)):
                    stem = f"{session}_{label}_{counts[label]:02d}"
                    cv2.imwrite(str(cfg.references_dir / label / f"{stem}.png"), shot)
                    last_saved[label] = shot
                    counts[label] += 1
                    print(f"  saved {label} ({counts[label]}/{cap_target})")

            if key == ord("q"):
                break
            if all(counts[l] >= cap_target for l in cfg.labels):
                print("[references] all apps have enough references.")
                break
    cv2.destroyAllWindows()
    print(f"[references] done: {_counts(cfg)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manual", action="store_true", help="SPACE to snapshot")
    ap.add_argument("--interval", type=float, default=2.5,
                    help="seconds between auto snapshots (auto mode)")
    ap.add_argument("--list", action="store_true", help="show counts and exit")
    args = ap.parse_args()
    if args.list:
        cfg = load_config()
        print("references per app:", _counts(cfg))
        return
    run(manual=args.manual, interval=args.interval)


if __name__ == "__main__":
    main()
