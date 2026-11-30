"""Glasses-reflection calibration: show known patterns full-screen, record the lens area.

    python -m src.lens_calib                                  # about 40 seconds
    python -m src.lens_calib --width 1920 --height 1080       # ask the camera for more pixels

Sit as you normally do, glasses on, with the room as dim as in your recordings.
A white screen appears first so the camera can find your face. Then keep your
head still and look at the middle of the screen while the patterns play (the
screen changes about once a second). ESC cancels.

What is shown, and what each pattern is for:
  black, white            where the screen's reflection sits in each lens (white minus black)
  red, green, blue        how the lens coating tints colours
  half screens, checkers  orientation (the reflection is mirrored) and coarse sharpness
  two letter charts       the smallest letter height that survives the reflection
  12 single dots          screen -> lens point pairs, for fitting the un-warping transform

Output: data/lens_calib/<session>/
  eyes/<nn>_<pattern>_<k>.png      eye band at camera resolution, K frames per pattern,
                                   the SAME pixel box for the whole run
  patterns/<nn>_<pattern>.png      what was on screen (320 px wide)
  full_white.png, full_black.png   the whole camera frame for those two patterns
  meta.json                        camera size, band box, pattern parameters
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import cv2
import numpy as np

from .config import load_config
from .faces import FaceCropper
from .lens import eye_band_box, eye_points

FONT = cv2.FONT_HERSHEY_SIMPLEX
CHART_ROWS = (("E F", 0.30), ("P L E", 0.20), ("F P E L", 0.13), ("L E F P E", 0.085), ("P F L E P F", 0.055))
DOT_XS, DOT_YS, DOT_RADIUS = (0.125, 0.375, 0.625, 0.875), (0.2, 0.5, 0.8), 0.03
# The dots sit on a GRAY background, not black: many webcams power themselves off on a
# fully black screen (they return a "camera off" placeholder), which kills the dark dot
# patterns. A gray field keeps the camera awake while a bright dot still gives a crisp,
# localized reflection to fit the geometry from. The plain gray field also serves as the
# reconstruction baseline (the eye under uniform light).
DOT_BG = 100


def _chart(w: int, h: int, fg: int, bg: int):
    """Rows of mirror-asymmetric letters, each row a smaller fraction of the screen height."""
    im = np.full((h, w, 3), bg, np.uint8)
    (_, base_h), _ = cv2.getTextSize("E", FONT, 1.0, 1)
    y = int(0.03 * h)
    rows = []
    for text, frac in CHART_ROWS:
        scale = frac * h / base_h
        thick = max(2, int(round(frac * h * 0.13)))
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
        cv2.putText(im, text, ((w - tw) // 2, y + th), FONT, scale, (fg, fg, fg), thick, cv2.LINE_AA)
        rows.append({"text": text, "height_frac_of_screen": frac, "height_px": th})
        y += th + int(0.035 * h)
    return im, rows


def make_patterns(w: int, h: int):
    """[(name, BGR image of size (h, w), parameters)] in display order."""
    solid = lambda bgr: np.full((h, w, 3), bgr, np.uint8)
    pats = [("black", solid((0, 0, 0)), {}), ("white", solid((255, 255, 255)), {}),
            ("red", solid((0, 0, 255)), {}), ("green", solid((0, 255, 0)), {}), ("blue", solid((255, 0, 0)), {})]
    im = solid((0, 0, 0)); im[:, : w // 2] = 255
    pats.append(("left_half", im, {}))
    im = solid((0, 0, 0)); im[: h // 2] = 255
    pats.append(("top_half", im, {}))
    for cols, rows in ((4, 3), (8, 5)):
        im = solid((0, 0, 0))
        for r in range(rows):
            for c in range(cols):
                if (r + c) % 2 == 0:
                    im[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols] = 255
        pats.append((f"checker_{cols}x{rows}", im, {"cols": cols, "rows": rows, "top_left": "white"}))
    for name, fg, bg in (("chart_light_on_dark", 255, 0), ("chart_dark_on_light", 0, 255)):
        im, rows_info = _chart(w, h, fg, bg)
        pats.append((name, im, {"rows": rows_info}))
    # plain gray field: the baseline (eye under uniform light) and the dots' background.
    pats.append(("graybg", solid((DOT_BG, DOT_BG, DOT_BG)), {}))
    rad = int(round(DOT_RADIUS * w))
    for j, fy in enumerate(DOT_YS):
        for i, fx in enumerate(DOT_XS):
            im = solid((DOT_BG, DOT_BG, DOT_BG))
            cv2.circle(im, (int(round(fx * w)), int(round(fy * h))), rad, (255, 255, 255), -1, cv2.LINE_AA)
            pats.append((f"dot_r{j}_c{i}", im, {"x": fx, "y": fy, "radius_frac_of_width": DOT_RADIUS,
                                                "background": DOT_BG}))
    return pats


def _intro(w: int, h: int, line2: str) -> np.ndarray:
    im = np.full((h, w, 3), 255, np.uint8)
    s = h / 900.0
    for k, text in enumerate(("Finding your face...", line2, "ESC cancels")):
        (tw, th), _ = cv2.getTextSize(text, FONT, 1.4 * s, max(2, int(3 * s)))
        cv2.putText(im, text, ((w - tw) // 2, int(h * (0.42 + 0.08 * k))), FONT, 1.4 * s,
                    (60, 60, 60), max(2, int(3 * s)), cv2.LINE_AA)
    return im


def _reflection_boxes(white: np.ndarray, black: np.ndarray):
    """Rough boxes of the screen reflection inside the eye band: the brightest parts
    of (white screen minus black screen). Skin is lit too, only less, so this is a
    first look, not a measurement."""
    d = cv2.cvtColor(white, cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.cvtColor(black, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = cv2.GaussianBlur(np.clip(d, 0, None), (0, 0), 1.5)
    top = float(np.percentile(d, 99.5))
    if top < 12:
        return []
    mask = (d > 0.55 * top).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = [tuple(int(v) for v in stats[i, :4]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.004 * d.size]
    return sorted(boxes, key=lambda b: -b[2] * b[3])[:2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=None, help="camera width to ask for (default: config)")
    ap.add_argument("--height", type=int, default=None, help="camera height to ask for (default: config)")
    ap.add_argument("--frames", type=int, default=5, help="camera frames saved per pattern")
    ap.add_argument("--settle", type=float, default=0.8, help="seconds to wait after each pattern change")
    args = ap.parse_args()

    cfg = load_config()
    try:
        import mss
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"mss is required: {e}")
    monitor = int(cfg.get("capture", "monitor", default=1))
    with mss.mss() as sct:
        mon = sct.monitors[monitor if monitor < len(sct.monitors) else 1]
        sw, sh = int(mon["width"]), int(mon["height"])

    cropper = FaceCropper(detector=cfg.get("preprocess", "detector", default="auto"))
    if cropper.backend != "mediapipe":
        raise SystemExit("The calibration needs the MediaPipe face landmarks (eye corners); "
                         "only the Haar fallback is available.")

    cam_idx = int(cfg.get("capture", "camera_index", default=0))
    req_w = args.width or int(cfg.get("capture", "frame_width", default=1280))
    req_h = args.height or int(cfg.get("capture", "frame_height", default=720))
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {cam_idx} (is another app using it?).")
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[lens_calib] camera delivers {fw}x{fh} (asked for {req_w}x{req_h}); screen {sw}x{sh}")

    win = "lens calibration"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def finish(msg: str | None = None):
        cap.release(); cv2.destroyAllWindows(); cropper.close()
        if msg:
            raise SystemExit(msg)

    # --- 1. find the face on a bright screen and fix the eye-band box ------------
    intro = _intro(sw, sh, "then hold still and look at the middle of the screen")
    boxes, t0 = [], time.time()
    while True:
        el = time.time() - t0
        if (el >= 4.0 and len(boxes) >= 5) or el >= 15.0:
            break
        cv2.imshow(win, intro)
        if (cv2.waitKey(1) & 0xFF) == 27:
            finish("cancelled")
        ok, frame = cap.read()
        if not ok:
            continue
        _, pts = cropper.detect(frame)
        # a little larger than in capture: the box stays fixed for the whole run
        bb = (eye_band_box(pts, frame.shape[1], frame.shape[0], pad_x=0.9, up=1.1, down=1.75)
              if pts is not None else None)
        if bb is not None:
            boxes.append(bb)
    if len(boxes) < 5:
        finish("Could not find your face. Face the camera with the screen lighting you, then run it again.")
    x0, y0, x1, y1 = (int(v) for v in np.median(np.array(boxes[-5:]), axis=0))

    session = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = cfg.frames_dir.parent / "lens_calib" / session
    (out / "eyes").mkdir(parents=True, exist_ok=True)
    (out / "patterns").mkdir(parents=True, exist_ok=True)
    cam_props = {p: float(cap.get(getattr(cv2, p))) for p in
                 ("CAP_PROP_FPS", "CAP_PROP_AUTO_EXPOSURE", "CAP_PROP_EXPOSURE", "CAP_PROP_GAIN")}

    # --- 2. play the patterns -----------------------------------------------------
    patterns = make_patterns(sw, sh)
    records, keep = [], {}
    for i, (name, img, params) in enumerate(patterns):
        cv2.imshow(win, img)
        t = time.time()
        while time.time() - t < args.settle:      # display + auto-exposure settle; drain old frames
            cap.read()
            if (cv2.waitKey(1) & 0xFF) == 27:
                finish(f"cancelled (partial run left in {out})")
        saved, first = 0, None
        for k in range(args.frames):
            ok, frame = cap.read()
            cv2.waitKey(1)
            if not ok:
                continue
            if first is None:
                first = frame
            cv2.imwrite(str(out / "eyes" / f"{i:02d}_{name}_{k}.png"), frame[y0:y1, x0:x1])
            saved += 1
        rec = {"index": i, "name": name, "frames_saved": saved, "t": round(time.time(), 3),
               "exposure": float(cap.get(cv2.CAP_PROP_EXPOSURE)), **params}
        if first is not None:
            rec["band_mean_brightness"] = round(float(first[y0:y1, x0:x1].mean()), 2)
            _, pts = cropper.detect(first)      # usually fails on dark patterns; that is fine
            rec["landmarks"] = eye_points(pts) if pts is not None else None
            if name in ("white", "black"):
                cv2.imwrite(str(out / f"full_{name}.png"), first)
                keep[name] = first[y0:y1, x0:x1].copy()
        cv2.imwrite(str(out / "patterns" / f"{i:02d}_{name}.png"),
                    cv2.resize(img, (320, max(1, round(320 * sh / sw))), interpolation=cv2.INTER_AREA))
        records.append(rec)
    finish()

    meta = {"session": session, "camera": {"index": cam_idx, "asked": [req_w, req_h], "got": [fw, fh], **cam_props},
            "screen_wh": [sw, sh], "monitor": monitor, "band": [x0, y0, x1, y1],
            "frames_per_pattern": args.frames, "settle_seconds": args.settle, "patterns": records}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"[lens_calib] saved {sum(r['frames_saved'] for r in records)} eye-band crops "
          f"({x1 - x0}x{y1 - y0} px each) for {len(records)} patterns -> {out}")
    if "white" in keep and "black" in keep:
        refl = _reflection_boxes(keep["white"], keep["black"])
        if refl:
            print("[lens_calib] first look at the reflection (white screen minus black screen): "
                  + ", ".join(f"about {b[2]}x{b[3]} px" for b in refl))
        else:
            print("[lens_calib] no clear reflection found between the white and black screens "
                  "(glasses off, or the screen brightness very low?)")


if __name__ == "__main__":
    main()
