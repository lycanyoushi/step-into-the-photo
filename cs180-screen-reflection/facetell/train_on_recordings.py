"""Train FaceTell's own classifier architecture on MY recordings (data/frames).

    python -m facetell.train_on_recordings

Same honest time-based split as src.train (last 20% of each app = validation), so the
number is directly comparable with outputs/figures/metrics.json. Uses their network
(built on their CBAM module), their preprocessing (resize to 800x800, ImageNet
normalisation) and their optimiser settings (Adam, lr 1e-3, weight decay 1e-4,
batch 16, 30 epochs). Not reproduced: their auxiliary "binary" loss, which only
rescales the main loss by a number derived from an ImageNet ResNet-50, and their
masking + super-resolution steps (my saved frames are already tight face crops).

Reports the LAST epoch and the mean of the last five; the best epoch is shown too
but is picked on the validation frames themselves, so it is optimistic.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .ft_common import DEFAULT_ARTIFACT, FaceTellNet, preprocess_bgr, their_modules
from src.config import load_config
from src.dataset import split_samples

ROOT = Path(__file__).resolve().parents[1]
CORRECTION = dict(sigma_s=0.90, Ts=10, sigma_e=0.1, Te=10)


def load(samples, size):
    x = torch.stack([preprocess_bgr(cv2.imread(str(s.face_path)), size) for s in samples])
    y = torch.tensor([s.label_idx for s in samples])
    return x, y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(0); np.random.seed(0)
    CBAM, corr_fn = their_modules(args.artifact)
    cfg = load_config()
    tr, va = split_samples(cfg)
    labels = cfg.labels
    print(f"train {len(tr)}  val {len(va)}  classes {labels}  input {args.size}x{args.size}")
    # keep tensors small in RAM: store at 128 and upsample per batch
    xtr, ytr = load(tr, 128); xva, yva = load(va, 128)
    up = lambda x: F.interpolate(x, size=(args.size, args.size), mode="bilinear", align_corners=False)

    net = FaceTellNet(len(labels), CBAM)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    hist = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            if len(b) < 2:
                continue
            opt.zero_grad()
            F.cross_entropy(net(up(xtr[b])), ytr[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(up(xva[i:i + 32])).argmax(1) for i in range(0, len(xva), 32)])
            pt = torch.cat([net(up(xtr[i:i + 32])).argmax(1) for i in range(0, len(xtr), 32)])
        va_acc = float((pv == yva).float().mean()); tr_acc = float((pt == ytr).float().mean())
        hist.append(dict(epoch=ep, train_acc=tr_acc, val_acc=va_acc))
        print(f"ep {ep:2d}/{args.epochs}  train_acc {tr_acc:.3f}  val_acc {va_acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    pv = pv.numpy(); yv = yva.numpy()
    cm = np.zeros((len(labels), len(labels)), int)
    for t, p in zip(yv, pv):
        cm[t, p] += 1
    # their label correction, on the validation frames in recording order
    order = np.argsort([s.face_path.stem for s in va])
    cor = np.argmax(corr_fn(np.eye(len(labels), dtype=int)[pv[order]], **CORRECTION), axis=1)
    res = dict(labels=labels, n_val=len(va), last_epoch_val_acc=hist[-1]["val_acc"],
               mean_last5_val_acc=float(np.mean([h["val_acc"] for h in hist[-5:]])),
               best_epoch_val_acc_OPTIMISTIC=max(h["val_acc"] for h in hist),
               last_epoch_val_acc_after_label_correction=float((cor == yv[order]).mean()),
               per_class_last_epoch={labels[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(len(labels))},
               confusion_true_by_predicted=cm.tolist(), history=hist)
    out = ROOT / "outputs" / "facetell"; out.mkdir(parents=True, exist_ok=True)
    with open(out / "their_architecture_on_my_recordings.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
