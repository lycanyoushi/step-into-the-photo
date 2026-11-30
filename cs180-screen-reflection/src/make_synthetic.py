"""Generate synthetic (face, screen, label) data to exercise the pipeline.

This is NOT a substitute for real captures — it fakes the reflection physics so
you can verify train/evaluate/timeline run end-to-end and see plausible figures
before (or instead of) recording. Each app gets a characteristic screen look;
the synthetic 'face' is tinted by the screen color to mimic reflected light.

    python -m src.make_synthetic --per-class 120
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from .config import load_config


def _base_screen(label: str, rng) -> np.ndarray:
    """Return an RGB screen image (thumb x thumb) characteristic of the app."""
    # characteristic (mean color, spatial pattern) per app label keyword
    key = label.lower()
    t = 32
    img = np.zeros((t, t, 3), np.float32)
    if "video" in key or "youtube" in key or "netflix" in key:
        # dynamic saturated color: random hue blocks
        hue = rng.uniform(0, 179)
        hsv = np.zeros((t, t, 3), np.float32)
        hsv[..., 0] = (hue + rng.uniform(-20, 20, (t, t))) % 180
        hsv[..., 1] = rng.uniform(0.6, 1.0)
        hsv[..., 2] = rng.uniform(0.5, 1.0)
        img = cv2.cvtColor((hsv * [1, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2RGB) / 255.0
    elif "code" in key or "vscode" in key or "ide" in key:
        img[:] = np.array([0.12, 0.14, 0.18])  # dark blue-gray editor
        img[2:6, 2:] = np.array([0.20, 0.22, 0.28])  # title bar
    elif "doc" in key or "word" in key:
        img[:] = np.array([0.95, 0.95, 0.96])  # white page
        img[:, :6] = np.array([0.2, 0.35, 0.7])  # blue ribbon on the left
    elif "map" in key:
        img[:] = np.array([0.80, 0.88, 0.80])  # map beige-green
        img[t // 2:, :] = np.array([0.60, 0.78, 0.90])  # water area
    else:
        img[:] = rng.uniform(0.2, 0.8, 3)
    img += rng.normal(0, 0.02, img.shape)
    return np.clip(img, 0, 1)


def _fake_face(mean_rgb: np.ndarray, size: int, rng) -> np.ndarray:
    """A face-ish oval tinted by the reflected screen color (RGB float)."""
    img = np.full((size, size, 3), 0.45, np.float32)  # skin base
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = size / 2
    oval = ((xx - cx) / (0.35 * size)) ** 2 + ((yy - cy) / (0.45 * size)) ** 2
    mask = (oval < 1).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), size * 0.04)
    skin = np.array([0.80, 0.62, 0.52], np.float32)
    img = img * (1 - mask[..., None]) + skin * mask[..., None]
    # reflected screen light: add a fraction of the screen color, brighter where lit
    reflect = 0.35 * mean_rgb + 0.15 * mean_rgb * rng.uniform(0.8, 1.2, 3)
    img = img + mask[..., None] * reflect
    img += rng.normal(0, 0.015, img.shape)
    return np.clip(img, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-class", type=int, default=120)
    ap.add_argument("--references", type=int, default=0,
                    help="also write this many synthetic hi-res references per app")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    cfg.ensure_dirs()
    rng = np.random.default_rng(args.seed)
    face_size = int(cfg.get("preprocess", "face_size", default=128))
    thumb = int(cfg.get("capture", "screen_thumb", default=32))

    total = 0
    for lab in cfg.labels:
        for i in range(args.per_class):
            scr = _base_screen(lab, rng)
            if scr.shape[0] != thumb:
                scr = cv2.resize(scr, (thumb, thumb))
            mean_rgb = scr.reshape(-1, 3).mean(0)
            face = _fake_face(mean_rgb, face_size, rng)
            stem = f"synthetic_{i:06d}"
            # save BGR for cv2
            cv2.imwrite(str(cfg.frames_dir / lab / f"{stem}.png"),
                        (face[..., ::-1] * 255).astype(np.uint8))
            cv2.imwrite(str(cfg.screens_dir / lab / f"{stem}.png"),
                        (scr[..., ::-1] * 255).astype(np.uint8))
            total += 1
        print(f"  {lab:12s} {args.per_class}")
    print(f"generated {total} synthetic pairs under {cfg.frames_dir.parent}")

    if args.references > 0:
        for lab in cfg.labels:
            for j in range(args.references):
                scr = _base_screen(lab, rng)
                hi = cv2.resize((scr[..., ::-1] * 255).astype(np.uint8), (360, 360),
                                interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(str(cfg.references_dir / lab / f"synthetic_ref_{j:02d}.png"), hi)
        print(f"generated {args.references} synthetic references/app under "
              f"{cfg.references_dir}")


if __name__ == "__main__":
    main()
