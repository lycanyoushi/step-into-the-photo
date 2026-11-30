"""Reconstruct a coarse screen image from the glasses reflection, stacking many frames.

Uses the geometry from `src.lens_geom`. For every webcam frame of a recording we:
  1. locate the iris (stored per frame by capture.py in data/meta/<session>.jsonl),
  2. re-centre the calibrated screen->lens map on that iris (handles small head motion),
  3. un-warp the lens reflection into screen space and subtract the dark-screen baseline,
  4. accumulate it, weighted by sharpness x brightness, onto a fine screen-space canvas.
Many frames with natural micro-motion average out noise and recover detail a single
frame can't (this is the "aggregate to the layout" idea). Dark frames carry almost no
reflection and get near-zero weight, so they drop out on their own. The two lenses are
merged. The result is a coarse thumbnail of the screen -- good for layout and colour
blocks, not for text (the reflection is only ~40 px across; see the report).

    python -m src.lens_recon --session 20261129-xxxxxx   # one recording
    python -m src.lens_recon --demo-calib                 # validate on the calib patterns

Writes outputs/lens/recon_<tag>.png (reconstruction vs the real screenshot).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .config import load_config

OW, OH = 128, 80          # screen-space reconstruction canvas (fine; stacking fills it)


def load_geom(cfg) -> dict:
    p = Path(cfg.figures_dir).parent / "lens" / "geom.json"
    if not p.exists():
        raise SystemExit("No geometry yet. Run: python -m src.lens_geom")
    g = json.loads(p.read_text())
    g["_dir"] = p.parent
    return g


def _screen_grid():
    gx, gy = np.meshgrid(np.linspace(0, 1, OW), np.linspace(0, 1, OH))
    return np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)


def _map_screen_to_lens(H, grid, iris_origin, iris_cal):
    """Screen[0,1] -> lens pixels, re-centred so the calib iris lands on `iris_origin`."""
    lp = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), H).reshape(-1, 2)
    return lp + (np.asarray(iris_origin, np.float32) - np.asarray(iris_cal, np.float32))


def _sample(img_gray, lens_pts):
    m = lens_pts.reshape(OH, OW, 2)
    return cv2.remap(img_gray, m[..., 0], m[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _baselines(geom, grid):
    """Per-lens dark-screen reflection in screen space (subtract to remove eye structure)."""
    out = {}
    for s, L in geom["lenses"].items():
        base = cv2.imread(str(geom["_dir"] / L["baseline"]))
        baseg = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lp = _map_screen_to_lens(np.array(L["H"], np.float32), grid, L["iris_cal"], L["iris_cal"])
        out[s] = _sample(baseg, lp)
    return out


def _accumulate(frames, geom, grid, baselines):
    """frames: list of (gray_band_crop, {A:iris_xy_local, B:iris_xy_local}). Returns merged recon."""
    num = np.zeros((OH, OW), np.float32)
    den = np.zeros((OH, OW), np.float32)
    used = 0
    for crop, irises in frames:
        for s, L in geom["lenses"].items():
            if s not in irises or irises[s] is None:
                continue
            lp = _map_screen_to_lens(np.array(L["H"], np.float32), grid, irises[s], L["iris_cal"])
            refl = _sample(crop, lp) - baselines[s]
            refl = np.clip(refl, 0, None)
            if refl.max() < 3:                      # dark screen -> no reflection
                continue
            sharp = cv2.Laplacian(refl, cv2.CV_32F).var()
            bright = float(refl.mean())
            w = sharp * bright
            if w <= 0:
                continue
            num += w * refl
            den += w
            used += 1
    recon = np.where(den > 0, num / np.maximum(den, 1e-6), 0)
    return recon, used


def _finish(recon):
    r = cv2.normalize(recon, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.resize(r, (OW * 4, OH * 4), interpolation=cv2.INTER_CUBIC)


def _panel(recon_img, truth_bgr, tag):
    truth = cv2.resize(truth_bgr, (recon_img.shape[1], recon_img.shape[0]), interpolation=cv2.INTER_AREA)
    lab = np.full((22, recon_img.shape[1], 3), 40, np.uint8)
    cv2.putText(lab, tag, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    labt = np.full((22, recon_img.shape[1], 3), 40, np.uint8)
    cv2.putText(labt, "actual screen", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    recon_bgr = cv2.cvtColor(recon_img, cv2.COLOR_GRAY2BGR) if recon_img.ndim == 2 else recon_img
    return np.vstack([labt, truth, np.full((5, recon_img.shape[1], 3), 80, np.uint8), lab, recon_bgr])


# ---- real recording -----------------------------------------------------------
def reconstruct_session(cfg, geom, session: str) -> None:
    eyes_dir = cfg.frames_dir.parent / "eyes"
    meta_p = cfg.frames_dir.parent / "meta" / f"{session}.jsonl"
    if not meta_p.exists():
        raise SystemExit(f"no meta for session {session} at {meta_p}")
    rows = [json.loads(l) for l in meta_p.read_text().splitlines() if l.strip()]
    grid = _screen_grid()
    baselines = _baselines(geom, grid)
    # split into CONTIGUOUS runs of one label: each held-still screen is its own stack,
    # so revisiting an app later (a different page) is not merged with the earlier one.
    runs: list[tuple[str, list]] = []
    for r in rows:
        stem = r["stem"]
        fp = eyes_dir / f"{stem}.png"
        if not fp.exists() or "band" not in r:
            continue
        crop = cv2.cvtColor(cv2.imread(str(fp)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        bx0, by0 = r["band"][0], r["band"][1]
        ir = {}
        for s, key in (("A", "iris_a"), ("B", "iris_b")):
            if key in r:
                ir[s] = [r[key][0] - bx0, r[key][1] - by0]
        label = r["label_at_capture"]
        if not runs or runs[-1][0] != label:
            runs.append((label, []))
        runs[-1][1].append((crop, ir, stem))
    out_dir = geom["_dir"]
    panels = []
    for i, (label, items) in enumerate(runs):
        if len(items) < 3:
            continue
        recon, used = _accumulate([(c, ir) for c, ir, _ in items], geom, grid, baselines)
        truth_fp = cfg.frames_dir.parent / "screens_hi" / f"{items[len(items)//2][2]}.png"
        truth = cv2.imread(str(truth_fp)) if truth_fp.exists() else np.zeros((OH, OW, 3), np.uint8)
        panels.append(_panel(_finish(recon), truth, f"{label} #{i}  ({used} stacked)"))
        panels.append(np.full((panels[-1].shape[0], 8, 3), 80, np.uint8))
        print(f"run {i} {label:10s}: stacked {used} reflections from {len(items)} frames")
    if panels:
        cv2.imwrite(str(out_dir / f"recon_{session}.png"), np.hstack(panels))
        print(f"-> {out_dir / f'recon_{session}.png'}")


# ---- validation on the calibration patterns ----------------------------------
def demo_calib(cfg, geom) -> None:
    from .lens_geom import iris_centres
    # use the SAME run the geometry was fit from (band/iris pixel scale must match)
    run = cfg.frames_dir.parent / "lens_calib" / geom["calib_run"]
    meta = json.loads((run / "meta.json").read_text())
    iris = iris_centres(meta)
    grid = _screen_grid()
    baselines = _baselines(geom, grid)
    panels = []
    for name in ("checker_8x5", "checker_4x3", "left_half", "top_half"):
        fs = sorted((run / "eyes").glob(f"*_{name}_*.png"))
        frames = [(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY).astype(np.float32), iris) for f in fs]
        recon, used = _accumulate(frames, geom, grid, baselines)
        truth = cv2.imread(str(sorted((run / "patterns").glob(f"*_{name}.png"))[0]))
        panels.append(_panel(_finish(recon), truth, f"{name} ({used})"))
        panels.append(np.full((panels[-1].shape[0], 8, 3), 80, np.uint8))
        print(f"{name:14s}: stacked {used} reflections from {len(fs)} frames")
    cv2.imwrite(str(geom["_dir"] / "recon_calib_demo.png"), np.hstack(panels))
    print(f"-> {geom['_dir'] / 'recon_calib_demo.png'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default=None, help="recording session id (data/meta/<id>.jsonl)")
    ap.add_argument("--demo-calib", action="store_true", help="validate on the calibration patterns")
    args = ap.parse_args()
    cfg = load_config()
    geom = load_geom(cfg)
    if not geom["lenses"]:
        raise SystemExit("geometry has no usable lens; re-run calibration + lens_geom.")
    if args.demo_calib:
        demo_calib(cfg, geom)
    elif args.session:
        reconstruct_session(cfg, geom, args.session)
    else:
        raise SystemExit("give --session <id> or --demo-calib")


if __name__ == "__main__":
    main()
