"""Their super-resolution step: run the bundled CAMixerSR x2 model over face crops.

    python -m facetell.super_resolve --per-app 3      # evenly spaced subset (CPU is slow)
    python -m facetell.super_resolve --per-app 0      # everything

Reads  <src>/<Category>/<App>/*.png   (default: the crops from extract_sample_faces)
Writes <out>/<Category>/<App>/*.png   at twice the size.

The bundled architecture file imports two things from the `basicsr` package, which
is not installed (and does not install cleanly on this Python). Both are tiny, so
they are provided here instead: a no-op registry and basicsr's `flow_warp`.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .ft_common import CATEGORY_APPS, DEFAULT_ARTIFACT


def _flow_warp(x, flow, interp_mode="bilinear", padding_mode="zeros", align_corners=True):
    """Same as basicsr.archs.arch_util.flow_warp."""
    _, _, h, w = x.size()
    gy, gx = torch.meshgrid(torch.arange(0, h).type_as(x), torch.arange(0, w).type_as(x), indexing="ij")
    vgrid = torch.stack((gx, gy), 2).float() + flow
    vx = 2.0 * vgrid[:, :, :, 0] / max(w - 1, 1) - 1.0
    vy = 2.0 * vgrid[:, :, :, 1] / max(h - 1, 1) - 1.0
    return F.grid_sample(x, torch.stack((vx, vy), dim=3), mode=interp_mode,
                         padding_mode=padding_mode, align_corners=align_corners)


class _Registry:
    def register(self, *a, **k):
        return (lambda cls: cls) if not a else a[0]


def load_sr(artifact: Path, weights: str = "CAMixerSRx2.pth"):
    base = artifact / "code" / "Face Segmentation and Reconstruction" / "CAMixerSR" / "CAMixerSR-main"
    for name in ("basicsr", "basicsr.archs", "basicsr.archs.arch_util", "basicsr.utils", "basicsr.utils.registry"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["basicsr.archs.arch_util"].flow_warp = _flow_warp
    sys.modules["basicsr.utils.registry"].ARCH_REGISTRY = _Registry()
    spec = importlib.util.spec_from_file_location("ft_camixersr", str(base / "codes" / "basicsr" / "archs" / "CAMixerSR_arch.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.CAMixerSR(scale=2, ratio=0.5)
    ck = torch.load(str(base / "pretrained_models" / "LightSR" / weights), map_location="cpu", weights_only=True)
    sd = ck.get("params_ema", ck.get("params", ck))
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


@torch.no_grad()
def upscale(net, img_bgr: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(np.ascontiguousarray(img_bgr[..., ::-1].transpose(2, 0, 1))).float().div(255).unsqueeze(0)
    y = net(x).clamp(0, 1)[0].numpy()
    return np.ascontiguousarray((y.transpose(1, 2, 0)[..., ::-1] * 255.0).round().astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    ap.add_argument("--src", type=Path, default=DEFAULT_ARTIFACT.parent / "faces")
    ap.add_argument("--out", type=Path, default=DEFAULT_ARTIFACT.parent / "faces_sr")
    ap.add_argument("--per-app", type=int, default=3)
    ap.add_argument("--weights", default="CAMixerSRx2.pth")
    args = ap.parse_args()
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # no idle sleep while running
    except Exception:
        pass
    net = load_sr(args.artifact, args.weights)
    fn = lambda p: int(re.search(r"_(\d+)\.png$", p.name).group(1))
    todo = []
    for c, apps in CATEGORY_APPS.items():
        for a in apps:
            ps = sorted((args.src / c / a).glob("*.png"), key=fn)
            if args.per_app and len(ps) > args.per_app:
                ps = [ps[k] for k in np.linspace(0, len(ps) - 1, args.per_app).astype(int)]
            todo += [(p, args.out / c / a / p.name) for p in ps]
    todo = [(s, d) for s, d in todo if not d.exists()]
    print(f"{len(todo)} crops to upscale", flush=True)
    t0 = time.time()
    for k, (s, d) in enumerate(todo, 1):
        out = upscale(net, cv2.imread(str(s)))
        d.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d), out)
        if k == 1 or k % 10 == 0:
            print(f"  {k}/{len(todo)}  {(time.time() - t0) / k:.1f}s each  {out.shape[1]}x{out.shape[0]}", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
