"""Small multi-task CNN: one face-crop backbone, three heads.

Heads
-----
  app    : app-category logits  (classification, FaceTell's task)
  rgb    : mean screen color     (reconstruction Tier A, 3 values in [0,1])
  thumb  : full NxN screen       (reconstruction Tier B, 3*N*N in [0,1])

Why multi-task: all three targets come from the SAME capture, and sharing a
backbone regularizes the features (the color/brightness cue that predicts the
app is the same cue that reconstructs the screen).

Kept deliberately small — this machine is CPU-only. ~0.5M params.
A light CBAM-style channel attention echoes FaceTell's use of attention.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Squeeze-excite / CBAM channel-attention (cheap, helps a bit)."""

    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(ch, max(ch // r, 4)), nn.ReLU(inplace=True),
            nn.Linear(max(ch // r, 4), ch),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = F.adaptive_avg_pool2d(x, 1).view(b, c)
        mx = F.adaptive_max_pool2d(x, 1).view(b, c)
        w = torch.sigmoid(self.fc(avg) + self.fc(mx)).view(b, c, 1, 1)
        return x * w


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class MultiTaskNet(nn.Module):
    def __init__(self, n_classes: int, thumb: int = 32, widths=(24, 48, 96)):
        super().__init__()
        self.thumb = thumb
        c1, c2, c3 = widths
        self.stem = conv_block(3, c1)       # 128 -> 64
        self.b2 = conv_block(c1, c2)        # 64 -> 32
        self.b3 = conv_block(c2, c3)        # 32 -> 16
        self.att = ChannelAttention(c3)
        feat = c3

        self.cls_head = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(feat, 64), nn.ReLU(inplace=True),
            nn.Linear(64, n_classes),
        )
        self.rgb_head = nn.Sequential(
            nn.Linear(feat, 32), nn.ReLU(inplace=True),
            nn.Linear(32, 3), nn.Sigmoid(),
        )
        # Tier B: decode a small thumbnail from the pooled feature vector.
        self.thumb_head = nn.Sequential(
            nn.Linear(feat, 3 * thumb * thumb), nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.att(x)
        g = F.adaptive_avg_pool2d(x, 1).flatten(1)  # [B, feat]
        logits = self.cls_head(g)
        rgb = self.rgb_head(g)
        thumb = self.thumb_head(g).view(-1, 3, self.thumb, self.thumb)
        return {"app": logits, "rgb": rgb, "thumb": thumb}


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = MultiTaskNet(n_classes=4, thumb=32)
    x = torch.randn(2, 3, 128, 128)
    out = net(x)
    print("params:", count_params(net))
    for k, v in out.items():
        print(f"  {k}: {tuple(v.shape)}")
