"""Is there app information in the FaceTell SAMPLE crops at all?

    python -m facetell.train_on_sample

For each category video (apps are consecutive 60 s segments), train a fresh copy of
their classifier on the first 80% of every app's frames and test on the last 20%.
This is a sanity check on the data + my preprocessing, not a reproduction of the
paper: the test frames come from the same minute as the training frames, so the
number is optimistic, and one participant's 30 frames per app is very little data.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .ft_common import CATEGORY_APPS, DEFAULT_ARTIFACT, FaceTellNet, preprocess_bgr, their_modules

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    ap.add_argument("--faces", type=Path, default=DEFAULT_ARTIFACT.parent / "faces")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()
    CBAM, _ = their_modules(args.artifact)
    fn = lambda p: int(re.search(r"_(\d+)\.png$", p.name).group(1))
    out = {}
    for cat, apps in CATEGORY_APPS.items():
        if len(apps) < 2:
            continue
        torch.manual_seed(0)
        xtr, ytr, xte, yte = [], [], [], []
        for k, a in enumerate(apps):
            ps = sorted((args.faces / cat / a).glob("*.png"), key=fn)
            cut = int(round(len(ps) * 0.8))
            for i, p in enumerate(ps):
                x = preprocess_bgr(cv2.imread(str(p)), args.size)
                (xtr if i < cut else xte).append(x); (ytr if i < cut else yte).append(k)
        xtr, xte = torch.stack(xtr), torch.stack(xte); ytr, yte = torch.tensor(ytr), torch.tensor(yte)
        net = FaceTellNet(len(apps), CBAM)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        accs = []
        for ep in range(args.epochs):
            net.train()
            perm = torch.randperm(len(xtr))
            for i in range(0, len(perm), 16):
                b = perm[i:i + 16]
                if len(b) < 2:
                    continue
                opt.zero_grad(); F.cross_entropy(net(xtr[b]), ytr[b]).backward(); opt.step()
            net.eval()
            with torch.no_grad():
                accs.append(float((net(xte).argmax(1) == yte).float().mean()))
                tr_acc = float((torch.cat([net(xtr[i:i + 32]).argmax(1) for i in range(0, len(xtr), 32)]) == ytr).float().mean())
        out[cat] = dict(apps=len(apps), train_frames=len(xtr), test_frames=len(xte), chance=1 / len(apps),
                        train_acc_last=tr_acc, test_acc_last=accs[-1], test_acc_mean_last5=float(np.mean(accs[-5:])))
        print(f"{cat:22s} apps {len(apps)}  train {len(xtr):3d}  test {len(xte):2d}  chance {1 / len(apps):.2f}  "
              f"train acc {tr_acc:.2f}  held-out acc {accs[-1]:.2f} (mean of last 5 epochs {np.mean(accs[-5:]):.2f})", flush=True)
    d = ROOT / "outputs" / "facetell"; d.mkdir(parents=True, exist_ok=True)
    (d / "their_architecture_on_their_sample.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
