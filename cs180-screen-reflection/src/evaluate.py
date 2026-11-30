"""Evaluate the trained model: classification + reconstruction, with figures.

    python -m src.evaluate

Writes to outputs/figures/:
  confusion_matrix.png   - normalized confusion matrix on the val set
  recon_rgb.png          - actual vs reconstructed mean screen color (val strip)
  recon_thumb.png        - grid of actual vs reconstructed screen thumbnails
  metrics.json           - accuracy, per-class, RMSEs
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import load_config
from .dataset import make_datasets
from .model import MultiTaskNet

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def load_model(cfg):
    ckpt = torch.load(cfg.models_dir / "model.pt", map_location="cpu", weights_only=False)
    net = MultiTaskNet(n_classes=len(ckpt["labels"]), thumb=ckpt["thumb"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt


def confusion(net, loader, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    with torch.no_grad():
        for face, label, _, _ in loader:
            pred = net(face)["app"].argmax(1)
            for t, p in zip(label.tolist(), pred.tolist()):
                cm[t, p] += 1
    return cm


def plot_confusion(cm, labels, path):
    if plt is None:
        return
    cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(5, 4.3))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Confusion (row-normalized)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def recon_figures(net, val_ds, cfg, thumb):
    """Build RGB strip + thumbnail grid comparing actual vs reconstructed."""
    n = min(16, len(val_ds))
    if n == 0:
        return None, None
    idxs = np.linspace(0, len(val_ds) - 1, n).astype(int)
    actual_rgb, pred_rgb = [], []
    actual_th, pred_th = [], []
    with torch.no_grad():
        for i in idxs:
            face, _, mean_rgb, th = val_ds[i]
            out = net(face.unsqueeze(0))
            actual_rgb.append(mean_rgb.numpy())
            pred_rgb.append(out["rgb"][0].numpy())
            actual_th.append(th.numpy())
            pred_th.append(out["thumb"][0].numpy())

    # --- RGB strip ---
    rgb_path = cfg.figures_dir / "recon_rgb.png"
    if plt is not None:
        fig, ax = plt.subplots(figsize=(8, 2.2))
        strip = np.zeros((2, n, 3), np.float32)
        strip[0] = np.stack(actual_rgb); strip[1] = np.clip(np.stack(pred_rgb), 0, 1)
        ax.imshow(strip, aspect="auto")
        ax.set_yticks([0, 1]); ax.set_yticklabels(["actual", "recon"])
        ax.set_xticks([]); ax.set_title("Mean screen color: actual vs reconstructed")
        fig.tight_layout(); fig.savefig(rgb_path, dpi=130); plt.close(fig)

    # --- thumbnail grid (CHW RGB -> HWC, build a mosaic with cv2) ---
    th_path = cfg.figures_dir / "recon_thumb.png"
    def chw_to_img(a):
        img = np.clip(np.transpose(a, (1, 2, 0)), 0, 1)
        img = (img[..., ::-1] * 255).astype(np.uint8)  # RGB->BGR for cv2
        return cv2.resize(img, (64, 64), interpolation=cv2.INTER_NEAREST)
    rows = []
    for a, p in zip(actual_th, pred_th):
        rows.append(np.hstack([chw_to_img(a), np.full((64, 4, 3), 255, np.uint8),
                               chw_to_img(np.clip(p, 0, 1))]))
    # stack in a grid of 4 columns
    cols = 4
    cells = [np.vstack([rows[r] for r in range(c, len(rows), cols)])
             for c in range(min(cols, len(rows)))]
    h = max(c.shape[0] for c in cells)
    cells = [np.vstack([c, np.full((h - c.shape[0], c.shape[1], 3), 255, np.uint8)])
             for c in cells]
    mosaic = np.hstack([np.hstack([c, np.full((h, 8, 3), 255, np.uint8)]) for c in cells])
    cv2.imwrite(str(th_path), mosaic)
    return rgb_path, th_path


def main():
    cfg = load_config()
    net, ckpt = load_model(cfg)
    _, val_ds, _ = make_datasets(cfg)
    if len(val_ds) == 0:
        raise SystemExit("Val set empty — capture more data and retrain.")
    val_ld = DataLoader(val_ds, batch_size=32, shuffle=False)
    labels = ckpt["labels"]; thumb = ckpt["thumb"]

    cm = confusion(net, val_ld, len(labels))
    acc = float(np.trace(cm) / max(cm.sum(), 1))
    per_class = {labels[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(len(labels))}

    # reconstruction RMSE
    rgb_se, th_se, n, n_px = 0.0, 0.0, 0, 0
    with torch.no_grad():
        for face, _, mean_rgb, th in val_ld:
            out = net(face)
            rgb_se += F.mse_loss(out["rgb"], mean_rgb, reduction="sum").item()
            th_se += F.mse_loss(out["thumb"], th, reduction="sum").item()
            n += face.shape[0]; n_px += th.numel()
    rgb_rmse = (rgb_se / max(n * 3, 1)) ** 0.5
    th_rmse = (th_se / max(n_px, 1)) ** 0.5

    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(cm, labels, cfg.figures_dir / "confusion_matrix.png")
    recon_figures(net, val_ds, cfg, thumb)

    metrics = dict(val_accuracy=acc, per_class_accuracy=per_class,
                   rgb_rmse=rgb_rmse, thumb_rmse=th_rmse,
                   n_val=len(val_ds), labels=labels,
                   confusion_matrix=cm.tolist())
    with open(cfg.figures_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"val accuracy        : {acc:.3f}  (n={len(val_ds)})")
    for lab, a in per_class.items():
        print(f"  {lab:12s} {a:.3f}")
    print(f"mean-RGB  RMSE      : {rgb_rmse:.3f}")
    print(f"thumbnail RMSE      : {th_rmse:.3f}")
    print(f"figures -> {cfg.figures_dir}")


if __name__ == "__main__":
    main()
