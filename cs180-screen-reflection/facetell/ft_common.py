"""Shared helpers for running the released FaceTell artifact (Zenodo 16925324).

The artifact lives OUTSIDE this repo (default C:/Users/EK/facetell_artifact/extracted)
and is passed in as a path. We import only the two small, side-effect-free modules
from it (CBAM.py, correction_algorithm.py) plus their MaskRCNN wrapper, and
re-declare the classifier here because the released test script cannot load its own
checkpoints correctly:

  * checkpoints name the output layers `fc3` / `fc4`; the released script names them
    `fc_main` / `fc_binary` and loads with strict=False, so the final layer would be
    left randomly initialised. We use the checkpoint's names.
  * the "Office Software" checkpoint has no spatial-attention conv (`cs1.conv`), so
    that model was evidently trained with channel attention only. We build the
    attention block to match whatever each checkpoint contains.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_ARTIFACT = Path(r"C:\Users\EK\facetell_artifact\extracted")

# Segment order inside each sample video (from their get_videos.py): 60 s per app.
CATEGORY_APPS = {
    "Web Applications": ["Searching", "News", "Shopping", "Email", "Social", "Sports"],
    "Office Software": ["Adobe Reader", "Word", "Excel", "Visio", "OneNote", "PowerPoint"],
    "Programming Software": ["MATLAB", "Visual Studio", "Eclipse", "PyCharm", "Vim", "Notepad"],
    "Multimedia Software": ["Tik Tok", "Disney", "Hulu", "Dts Sound", "iHeartRadio",
                            "Netflix", "Crunchyroll", "Pandora"],
    "OS Applications": ["Files Searching", "OS Setting"],
    "Video Conferencing": ["Video Conferencing"],
}

# Two class orders appear in the release. Which one the tier-1 checkpoint was trained
# with is decided empirically in run_pretrained.py.
T1_ORDER_TEST = ["Web Applications", "Multimedia Software", "Office Software",
                 "OS Applications", "Programming Software", "Video Conferencing"]
T1_ORDER_TRAIN = ["Video Conferencing", "Multimedia Software", "Office Software",
                  "OS Applications", "Programming Software", "Web Applications"]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def their_modules(artifact: Path):
    """(CBAMLayer, heuristic_label_correction) straight from the released code."""
    sci = artifact / "code" / "Screen Content Inference"
    cbam = _load_module("ft_cbam", sci / "train" / "CBAM.py")
    corr = _load_module("ft_correction", sci / "test" / "correction_algorithm.py")
    return cbam.CBAMLayer, corr.heuristic_label_correction


def their_maskrcnn(artifact: Path):
    seg = artifact / "code" / "Face Segmentation and Reconstruction" / "Human Face Segmentation"
    return _load_module("ft_mask_face", seg / "mask_face.py").MaskRCNN


class ResidualConv(nn.Module):
    def __init__(self, ch=3):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)) + x)


class FaceTellNet(nn.Module):
    """Their classifier: 3x3 residual conv -> CBAM -> conv to ONE channel ->
    average-pool to 32x32 -> MLP (1024-512-256-classes)."""

    def __init__(self, num_class: int, cbam_layer_cls, spatial_attention: bool = True):
        super().__init__()
        self.residual_conv1 = ResidualConv(3)
        self.cs1 = cbam_layer_cls(channel=3)
        self.spatial_attention = spatial_attention
        if not spatial_attention:
            del self.cs1.conv
        self.conv = nn.Conv2d(3, 1, 3, 1, 1, bias=False)
        self.pool = nn.AdaptiveAvgPool2d((32, 32))
        self.fc1 = nn.Linear(32 * 32, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_class)
        self.fc4 = nn.Linear(256, 1)

    def _attention(self, x):
        c = self.cs1
        if self.spatial_attention:
            return c(x)
        ch = c.sigmoid(c.mlp(c.max_pool(x)) + c.mlp(c.avg_pool(x)))
        return ch * x

    def forward(self, x):
        x = self._attention(self.residual_conv1(x))
        x = self.pool(self.conv(x)).flatten(1)
        x = F.relu(self.fc2(F.relu(self.fc1(x))))
        return self.fc3(x)


def load_checkpoint(path: Path, cbam_layer_cls) -> FaceTellNet:
    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    if all(k.startswith("module.") for k in sd):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    net = FaceTellNet(sd["fc3.weight"].shape[0], cbam_layer_cls,
                      spatial_attention="cs1.conv.weight" in sd)
    net.load_state_dict(sd, strict=True)   # strict: nothing may be silently skipped
    net.eval()
    return net


def find_checkpoint(artifact: Path, startswith: str) -> Path:
    root = artifact / "results" / "pretrain_models"
    for d in sorted(root.iterdir()):
        if d.name.replace("  ", " ").startswith(startswith):
            return next(d.glob("*.pth"))
    raise FileNotFoundError(startswith)


def preprocess_bgr(img_bgr: np.ndarray, size: int = 800) -> torch.Tensor:
    """Their transform: Resize((800,800)) -> ToTensor -> ImageNet normalise (RGB)."""
    import cv2
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.transpose(x, (2, 0, 1)))


@torch.no_grad()
def predict_logits(net: FaceTellNet, paths: list[Path], batch: int = 8, size: int = 800) -> np.ndarray:
    import cv2
    out = []
    for i in range(0, len(paths), batch):
        xs = torch.stack([preprocess_bgr(cv2.imread(str(p)), size) for p in paths[i:i + batch]])
        out.append(net(xs).numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)
