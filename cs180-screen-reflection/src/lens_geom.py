"""Fit and store the screen->lens reflection geometry from a lens_calib run.

The front surface of each glasses lens is a convex mirror: the screen (a plane) maps
to a small image on the lens. Over the little region the reflection occupies we model
that map with a homography  screen[0,1]^2 -> lens-band pixels, fitted from the 12
calibration dots (found near the iris, where the reflection sits). We also keep the
dark-screen eye as a baseline, so a bright frame minus the baseline isolates the
reflection overlay. Everything is stored relative to the iris centre, so it can be
re-centred on a moving eye at reconstruction time.

    python -m src.lens_geom                       # newest run under data/lens_calib
    python -m src.lens_geom --run <dir> --check    # also write a checker un-warp test

Writes outputs/lens/geom.json (+ baseline_*.png, and check.png with --check).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .config import load_config

SIDES = ("A", "B")  # A = image-left lens (subject's right eye), B = image-right lens
SEARCH_R = 26       # px around the iris to search for a dot reflection


def _runs_dir(cfg) -> Path:
    return cfg.frames_dir.parent / "lens_calib"


def newest_run(cfg) -> Path | None:
    d = _runs_dir(cfg)
    runs = sorted((p for p in d.glob("*") if (p / "meta.json").exists()), key=lambda p: p.name)
    return runs[-1] if runs else None


def mean_pattern(run: Path, name: str) -> np.ndarray:
    fs = sorted((run / "eyes").glob(f"*_{name}_*.png"))
    if not fs:
        raise FileNotFoundError(f"no frames for pattern {name} in {run}")
    return np.mean([cv2.imread(str(f)).astype(np.float32) for f in fs], axis=0)


def iris_centres(meta: dict) -> dict:
    """Median iris centre per lens, in band-local pixels (head is still during calib)."""
    bx0, by0 = meta["band"][:2]
    acc = {"A": [], "B": []}
    for p in meta["patterns"]:
        lm = p.get("landmarks")
        if lm:
            acc["A"].append([lm["iris_a"][0] - bx0, lm["iris_a"][1] - by0])
            acc["B"].append([lm["iris_b"][0] - bx0, lm["iris_b"][1] - by0])
    return {s: [float(v) for v in np.median(acc[s], axis=0)] for s in SIDES if acc[s]}


def baseline_name(run: Path) -> str:
    """The gray field if present (camera stays on), else the old black frame."""
    return "graybg" if sorted((run / "eyes").glob("*_graybg_*.png")) else "black"


def _dot_correspondences(run: Path, meta: dict, iris: dict):
    """Per lens: list of (screen_x, screen_y, lens_x, lens_y) from the dot patterns."""
    blackg = cv2.cvtColor(mean_pattern(run, baseline_name(run)).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    corr = {s: [] for s in SIDES}
    for p in meta["patterns"]:
        if not p["name"].startswith("dot_"):
            continue
        g = cv2.cvtColor(mean_pattern(run, p["name"]).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        d = cv2.GaussianBlur(np.clip(g - blackg, 0, None), (0, 0), 1.0)
        for s in iris:
            cx, cy = iris[s]
            x0, y0 = max(0, int(cx - SEARCH_R)), max(0, int(cy - SEARCH_R))
            win = d[y0:int(cy + SEARCH_R), x0:int(cx + SEARCH_R)]
            if win.size == 0:
                continue
            _, mx, _, loc = cv2.minMaxLoc(win)
            if mx > 4:
                corr[s].append((p["x"], p["y"], loc[0] + x0, loc[1] + y0))
    return corr


def fit(run: Path) -> dict:
    meta = json.loads((run / "meta.json").read_text())
    iris = iris_centres(meta)
    if not iris:
        raise RuntimeError("no iris landmarks in this calibration run; re-record it in a lit pose.")
    corr = _dot_correspondences(run, meta, iris)
    out_dir = Path(load_config().figures_dir).parent / "lens"
    out_dir.mkdir(parents=True, exist_ok=True)

    black = mean_pattern(run, baseline_name(run))   # eye under uniform light (gray field)
    geom = {"calib_run": run.name, "screen_wh": meta["screen_wh"], "band_wh": [meta["band"][2] - meta["band"][0],
            meta["band"][3] - meta["band"][1]], "search_r": SEARCH_R, "lenses": {}}
    for s in SIDES:
        c = corr.get(s, [])
        if len(c) < 4:
            print(f"lens {s}: only {len(c)} dot correspondences; skipped.")
            continue
        src = np.array([[a, b] for a, b, _, _ in c], np.float32)
        dst = np.array([[u, v] for _, _, u, v in c], np.float32)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if H is None:
            print(f"lens {s}: homography fit failed; skipped.")
            continue
        proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
        err = np.linalg.norm(proj - dst, axis=1)
        inl = int(mask.sum())
        # baseline eye crop (grayscale) stored whole-band; re-centred by iris at recon time
        base_path = out_dir / f"baseline_{s}.png"
        cv2.imwrite(str(base_path), black.astype(np.uint8))
        geom["lenses"][s] = {"H": H.tolist(), "iris_cal": iris[s], "n_corr": len(c),
                             "inliers": inl, "reproj_med_px": round(float(np.median(err)), 2),
                             "baseline": base_path.name}
        print(f"lens {s}: {inl}/{len(c)} inliers, median reproj {np.median(err):.2f}px -> stored")
    (out_dir / "geom.json").write_text(json.dumps(geom, indent=2))
    print(f"geometry -> {out_dir / 'geom.json'}")
    return geom


def screen_to_lens(H: np.ndarray, grid01: np.ndarray) -> np.ndarray:
    """Map an (N,2) array of screen points in [0,1] to lens-band pixel coords."""
    return cv2.perspectiveTransform(grid01.reshape(-1, 1, 2).astype(np.float32), H).reshape(-1, 2)


def unwarp_checker(run: Path, geom: dict, out_path: Path, ow: int = 160, oh: int = 100) -> None:
    """Sanity figure: un-warp the checker reflection to screen space, both lenses merged."""
    refl = np.clip(mean_pattern(run, "checker_8x5") - mean_pattern(run, baseline_name(run)), 0, 255).astype(np.uint8)
    reflg = cv2.cvtColor(refl, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = np.meshgrid(np.linspace(0, 1, ow), np.linspace(0, 1, oh))
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    recons = []
    for s, L in geom["lenses"].items():
        lp = screen_to_lens(np.array(L["H"], np.float32), grid).reshape(oh, ow, 2).astype(np.float32)
        recons.append(cv2.remap(reflg, lp[..., 0], lp[..., 1], cv2.INTER_LINEAR))
    if not recons:
        return
    merged = cv2.normalize(np.mean(recons, 0), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    truth = cv2.resize(cv2.imread(str(sorted((run / "patterns").glob("*_checker_8x5.png"))[0])), (ow, oh))
    stack = np.vstack([truth, np.full((4, ow, 3), 80, np.uint8), cv2.cvtColor(merged, cv2.COLOR_GRAY2BGR)])
    cv2.imwrite(str(out_path), cv2.resize(stack, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    print(f"check figure -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=None, help="a data/lens_calib/<session> dir (default: newest)")
    ap.add_argument("--check", action="store_true", help="also write the checker un-warp figure")
    args = ap.parse_args()
    cfg = load_config()
    run = args.run or newest_run(cfg)
    if run is None:
        raise SystemExit("No calibration run found. Run: python -m src.lens_calib")
    print(f"[lens_geom] fitting from {run}")
    geom = fit(run)
    if args.check and geom["lenses"]:
        unwarp_checker(run, geom, Path(cfg.figures_dir).parent / "lens" / "check.png")


if __name__ == "__main__":
    main()
