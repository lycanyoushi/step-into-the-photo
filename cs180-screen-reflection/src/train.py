"""Train the multi-task net (app classification + screen reconstruction).

    python -m src.train                 # train with config.yaml settings
    python -m src.train --epochs 40

Saves the best-val model to outputs/models/model.pt along with label names and
the config needed to rebuild the architecture.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import load_config
from .dataset import make_datasets, dataset_summary
from .model import MultiTaskNet, count_params


def evaluate(net, loader, device, tier_b):
    net.eval()
    n, correct = 0, 0
    rgb_se, thumb_se, n_px = 0.0, 0.0, 0
    with torch.no_grad():
        for face, label, mean_rgb, thumb in loader:
            face = face.to(device); label = label.to(device)
            mean_rgb = mean_rgb.to(device); thumb = thumb.to(device)
            out = net(face)
            pred = out["app"].argmax(1)
            correct += (pred == label).sum().item()
            n += label.numel()
            rgb_se += F.mse_loss(out["rgb"], mean_rgb, reduction="sum").item()
            if tier_b:
                thumb_se += F.mse_loss(out["thumb"], thumb, reduction="sum").item()
                n_px += thumb.numel()
    acc = correct / max(n, 1)
    rgb_rmse = (rgb_se / max(n * 3, 1)) ** 0.5
    thumb_rmse = (thumb_se / max(n_px, 1)) ** 0.5 if tier_b and n_px else float("nan")
    return acc, rgb_rmse, thumb_rmse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--w-rgb", type=float, default=1.0, help="weight on mean-RGB loss")
    ap.add_argument("--w-thumb", type=float, default=1.0, help="weight on thumbnail loss")
    args = ap.parse_args()

    cfg = load_config()
    epochs = args.epochs or int(cfg.get("train", "epochs", default=25))
    bs = args.batch_size or int(cfg.get("train", "batch_size", default=32))
    lr = args.lr or float(cfg.get("train", "lr", default=1e-3))
    seed = int(cfg.get("train", "seed", default=0))
    tier_b = bool(cfg.get("recon", "tier_b_thumbnail", default=True))
    thumb = int(cfg.get("capture", "screen_thumb", default=32))

    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cpu")  # CPU-only machine

    print(dataset_summary(cfg))
    train_ds, val_ds, _ = make_datasets(cfg)
    if len(train_ds) == 0:
        raise SystemExit("\nNo training data. Run `python -m src.capture` first.")
    if len(val_ds) == 0:
        print("\n[warn] val set is empty (too few frames). Capture more per app.")

    train_ld = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_ld = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)

    net = MultiTaskNet(n_classes=len(cfg.labels), thumb=thumb).to(device)
    print(f"\nmodel params: {count_params(net):,}  classes: {cfg.labels}")
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_acc, best_state = -1.0, None
    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        run_loss = 0.0
        for face, label, mean_rgb, thumb_t in train_ld:
            face = face.to(device); label = label.to(device)
            mean_rgb = mean_rgb.to(device); thumb_t = thumb_t.to(device)
            opt.zero_grad()
            out = net(face)
            loss = F.cross_entropy(out["app"], label)
            loss = loss + args.w_rgb * F.mse_loss(out["rgb"], mean_rgb)
            if tier_b:
                loss = loss + args.w_thumb * F.mse_loss(out["thumb"], thumb_t)
            loss.backward()
            opt.step()
            run_loss += loss.item() * label.numel()
        sched.step()

        tr_acc, _, _ = evaluate(net, train_ld, device, tier_b)
        if len(val_ds) > 0:
            va_acc, rgb_rmse, thumb_rmse = evaluate(net, val_ld, device, tier_b)
        else:
            va_acc, rgb_rmse, thumb_rmse = float("nan"), float("nan"), float("nan")
        history.append(dict(epoch=ep, train_acc=tr_acc, val_acc=va_acc,
                            rgb_rmse=rgb_rmse, thumb_rmse=thumb_rmse))
        print(f"ep {ep:3d}/{epochs}  loss {run_loss/len(train_ds):.3f}  "
              f"train_acc {tr_acc:.3f}  val_acc {va_acc:.3f}  "
              f"rgb_rmse {rgb_rmse:.3f}  thumb_rmse {thumb_rmse:.3f}")

        score = va_acc if len(val_ds) > 0 else tr_acc
        if score > best_acc:
            best_acc = score
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.models_dir / "model.pt"
    torch.save({
        "state_dict": best_state,
        "labels": cfg.labels,
        "thumb": thumb,
        "face_size": int(cfg.get("preprocess", "face_size", default=128)),
        "best_val_acc": best_acc,
        "history": history,
    }, out_path)
    with open(cfg.models_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nsaved {out_path}  best_val_acc={best_acc:.3f}  "
          f"({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
