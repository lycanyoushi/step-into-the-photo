"""Build train/val datasets from captured pairs.

Each sample = (face crop, app label, screen thumbnail). The face is the input;
the label and the screen thumbnail are the two supervision targets (classify +
reconstruct).

HONEST SPLIT: adjacent webcam frames are near-duplicates, so a random split
leaks val into train and inflates accuracy. We split by TIME: within each app,
the last `val_fraction` of frames (chronological, by filename stem) are val.
This mirrors "train on earlier usage, test on later usage".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config, load_config
from .faces import face_to_tensor


@dataclass
class Sample:
    face_path: Path
    screen_path: Path
    label_idx: int


def _collect(cfg: Config) -> dict[str, list[Sample]]:
    """Per-label, time-sorted list of samples that have BOTH face and screen."""
    l2i = cfg.label_to_index()
    per_label: dict[str, list[Sample]] = {lab: [] for lab in cfg.labels}
    for lab in cfg.labels:
        fdir = cfg.frames_dir / lab
        sdir = cfg.screens_dir / lab
        if not fdir.exists():
            continue
        for fp in sorted(fdir.glob("*.png")):  # stems are chronological
            sp = sdir / fp.name
            if sp.exists():
                per_label[lab].append(Sample(fp, sp, l2i[lab]))
    return per_label


def split_samples(cfg: Config) -> tuple[list[Sample], list[Sample]]:
    """Time-based per-label split into (train, val)."""
    vf = float(cfg.get("train", "val_fraction", default=0.2))
    per_label = _collect(cfg)
    train, val = [], []
    for lab, samples in per_label.items():
        n = len(samples)
        if n == 0:
            continue
        n_val = max(1, int(round(n * vf))) if n > 1 else 0
        cut = n - n_val
        train.extend(samples[:cut])
        val.extend(samples[cut:])
    return train, val


class FaceScreenDataset(Dataset):
    """Returns (face_chw, label_idx, mean_rgb[3], thumb_chw)."""

    def __init__(self, samples: list[Sample], face_size: int, thumb: int):
        self.samples = samples
        self.face_size = face_size
        self.thumb = thumb

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        face = cv2.imread(str(s.face_path), cv2.IMREAD_COLOR)
        if face is None:
            raise FileNotFoundError(s.face_path)
        if face.shape[0] != self.face_size:
            face = cv2.resize(face, (self.face_size, self.face_size))
        face_t = torch.from_numpy(face_to_tensor(face))  # 3xHxW, RGB [0,1]

        scr = cv2.imread(str(s.screen_path), cv2.IMREAD_COLOR)
        if scr is None:
            raise FileNotFoundError(s.screen_path)
        if scr.shape[0] != self.thumb:
            scr = cv2.resize(scr, (self.thumb, self.thumb))
        scr_rgb = cv2.cvtColor(scr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        thumb_t = torch.from_numpy(np.transpose(scr_rgb, (2, 0, 1)))  # 3xTxT
        mean_rgb = torch.from_numpy(scr_rgb.reshape(-1, 3).mean(0))   # [3]

        return face_t, s.label_idx, mean_rgb, thumb_t


def make_datasets(cfg: Config | None = None):
    cfg = cfg or load_config()
    face_size = int(cfg.get("preprocess", "face_size", default=128))
    thumb = int(cfg.get("capture", "screen_thumb", default=32))
    train_s, val_s = split_samples(cfg)
    train_ds = FaceScreenDataset(train_s, face_size, thumb)
    val_ds = FaceScreenDataset(val_s, face_size, thumb)
    return train_ds, val_ds, cfg


def dataset_summary(cfg: Config | None = None) -> str:
    cfg = cfg or load_config()
    per = _collect(cfg)
    train_s, val_s = split_samples(cfg)

    def counts(samples):
        c = [0] * len(cfg.labels)
        for s in samples:
            c[s.label_idx] += 1
        return c

    lines = ["label         total  train   val"]
    tc, vc = counts(train_s), counts(val_s)
    for i, lab in enumerate(cfg.labels):
        total = len(per[lab])
        lines.append(f"{lab:12s} {total:6d} {tc[i]:6d} {vc[i]:5d}")
    lines.append(f"{'TOTAL':12s} {len(train_s)+len(val_s):6d} "
                 f"{len(train_s):6d} {len(val_s):5d}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(dataset_summary())
