"""Identify-then-render reconstruction with a confidence gate.

Given a face crop, the multi-task model yields (app probs, mean screen RGB,
coarse thumbnail). The gate then decides:

  CONFIDENT (top1 >= tau and margin >= margin_min, and references exist):
      -> RENDER: pick the predicted app's canonical screenshot that best matches
         the recovered coarse screen, tint it toward the recovered lighting, and
         show that. This is the recognizable reconstruction.

  UNCERTAIN:
      -> COARSE: show the recovered mean color + blurry thumbnail + a hedged
         label. Graceful degradation — "too little info to reconstruct, here's
         the gist and a guess."

CLI:
    python -m src.reconstruct --gallery   # build a val-set comparison grid
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

from .config import Config, load_config
from .faces import face_to_tensor
from .model import MultiTaskNet


# --- reference library -----------------------------------------------------
def load_references(cfg: Config, thumb: int):
    """Return {label: [ {image(BGR), thumb(3xTxT RGB float), mean_rgb[3]} ]}."""
    refs: dict[str, list[dict]] = {lab: [] for lab in cfg.labels}
    for lab in cfg.labels:
        d = cfg.references_dir / lab
        if not d.exists():
            continue
        for p in sorted(d.glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            small = cv2.resize(img, (thumb, thumb), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            refs[lab].append(dict(image=img,
                                  thumb=np.transpose(rgb, (2, 0, 1)),
                                  mean_rgb=rgb.reshape(-1, 3).mean(0)))
    return refs


def _tint(img_bgr, recovered_mean_rgb, strength):
    """Scale a reference toward the recovered mean color (per channel)."""
    recovered_bgr = recovered_mean_rgb[::-1].astype(np.float32)  # RGB->BGR
    cur = img_bgr.reshape(-1, 3).mean(0).astype(np.float32) / 255.0 + 1e-4
    ratio = np.clip(recovered_bgr / cur, 0.4, 2.5)
    ratio = (1 - strength) * np.ones(3, np.float32) + strength * ratio
    out = np.clip(img_bgr.astype(np.float32) * ratio, 0, 255).astype(np.uint8)
    return out


class ReconEngine:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        ckpt = torch.load(self.cfg.models_dir / "model.pt",
                          map_location="cpu", weights_only=False)
        self.labels = ckpt["labels"]
        self.thumb = ckpt["thumb"]
        self.face_size = ckpt["face_size"]
        self.net = MultiTaskNet(n_classes=len(self.labels), thumb=self.thumb)
        self.net.load_state_dict(ckpt["state_dict"]); self.net.eval()
        self.refs = load_references(self.cfg, self.thumb)

        r = self.cfg.get
        self.tau = float(r("reconstruct", "tau_confidence", default=0.70))
        self.margin_min = float(r("reconstruct", "margin_min", default=0.15))
        self.render_size = int(r("reconstruct", "render_size", default=360))
        self.tint = bool(r("reconstruct", "tint_to_recovered", default=True))
        self.tint_strength = float(r("reconstruct", "tint_strength", default=0.6))

    # --- model forward ---------------------------------------------------
    def predict(self, face_bgr):
        if face_bgr.shape[0] != self.face_size:
            face_bgr = cv2.resize(face_bgr, (self.face_size, self.face_size))
        t = torch.from_numpy(face_to_tensor(face_bgr)).unsqueeze(0)
        with torch.no_grad():
            out = self.net(t)
            probs = torch.softmax(out["app"], 1)[0].numpy()
            mean_rgb = out["rgb"][0].numpy()
            thumb = out["thumb"][0].numpy()
        return probs, mean_rgb, thumb

    # --- reference matching ---------------------------------------------
    def _best_reference(self, label, thumb_pred, mean_rgb):
        cands = self.refs.get(label, [])
        if not cands:
            return None, -1
        best_i, best_c = -1, 1e9
        for i, r in enumerate(cands):
            cost = float(np.mean((r["thumb"] - thumb_pred) ** 2)) \
                + 0.5 * float(np.sum((r["mean_rgb"] - mean_rgb) ** 2))
            if cost < best_c:
                best_c, best_i = cost, i
        return cands[best_i], best_i

    # --- renderers -------------------------------------------------------
    def _render_reference(self, ref, mean_rgb):
        img = cv2.resize(ref["image"], (self.render_size, self.render_size))
        if self.tint:
            img = _tint(img, mean_rgb, self.tint_strength)
        return img

    def _render_coarse(self, thumb_pred, mean_rgb, label, conf):
        rgb = np.clip(np.transpose(thumb_pred, (1, 2, 0)), 0, 1)
        bgr = (rgb[..., ::-1] * 255).astype(np.uint8)
        img = cv2.resize(bgr, (self.render_size, self.render_size),
                         interpolation=cv2.INTER_LINEAR)
        img = cv2.GaussianBlur(img, (0, 0), self.render_size * 0.02)
        # mean-color frame
        col = tuple(int(c) for c in (np.clip(mean_rgb, 0, 1)[::-1] * 255))
        cv2.rectangle(img, (0, 0), (self.render_size - 1, self.render_size - 1), col, 10)
        cv2.putText(img, f"uncertain (p={conf:.2f})", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, f"best guess: {label}?", (12, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    # --- the gate --------------------------------------------------------
    def reconstruct(self, face_bgr=None, probs=None, mean_rgb=None, thumb=None):
        """Decide + render. Pass a face, OR precomputed (probs, mean_rgb, thumb)
        (e.g. temporally smoothed probs from timeline)."""
        if probs is None:
            probs, mean_rgb, thumb = self.predict(face_bgr)
        order = np.argsort(probs)[::-1]
        top1 = int(order[0])
        conf = float(probs[top1])
        margin = float(conf - probs[order[1]]) if len(order) > 1 else conf
        label = self.labels[top1]

        can_render = (conf >= self.tau and margin >= self.margin_min
                      and len(self.refs.get(label, [])) > 0)
        if can_render:
            ref, idx = self._best_reference(label, thumb, mean_rgb)
            if ref is not None:
                img = self._render_reference(ref, mean_rgb)
                return dict(mode="render", app=label, conf=conf, margin=margin,
                            ref_index=idx, image=img, mean_rgb=mean_rgb, thumb=thumb)
        img = self._render_coarse(thumb, mean_rgb, label, conf)
        return dict(mode="coarse", app=label, conf=conf, margin=margin,
                    ref_index=-1, image=img, mean_rgb=mean_rgb, thumb=thumb)


# --- offline gallery over the val set (for the report) ---------------------
def build_gallery():
    from .dataset import make_datasets
    cfg = load_config()
    eng = ReconEngine(cfg)
    _, val_ds, _ = make_datasets(cfg)
    if len(val_ds) == 0:
        raise SystemExit("Val set empty — capture + train first.")
    nref = sum(len(v) for v in eng.refs.values())
    if nref == 0:
        print("[reconstruct] WARNING: no references found -> everything will be "
              "coarse. Run `python -m src.references` first.")

    n = min(10, len(val_ds))
    idxs = np.linspace(0, len(val_ds) - 1, n).astype(int)
    rows = []
    S = eng.render_size
    for i in idxs:
        face_t, label_i, mean_rgb_gt, thumb_gt = val_ds[i]
        face_bgr = cv2.cvtColor((np.transpose(face_t.numpy(), (1, 2, 0)) * 255)
                                .astype(np.uint8), cv2.COLOR_RGB2BGR)
        dec = eng.reconstruct(face_bgr)
        # panels: face | recon (render/coarse) | actual screen
        face_p = cv2.resize(face_bgr, (S, S))
        recon_p = dec["image"]
        gt = np.clip(np.transpose(thumb_gt.numpy(), (1, 2, 0)), 0, 1)
        gt_p = cv2.resize((gt[..., ::-1] * 255).astype(np.uint8), (S, S),
                          interpolation=cv2.INTER_NEAREST)
        tag = np.full((28, S * 3, 3), 25, np.uint8)
        cv2.putText(tag, f"true={eng.labels[label_i]}   mode={dec['mode']}   "
                    f"pred={dec['app']} p={dec['conf']:.2f}",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.vstack([tag, np.hstack([face_p, recon_p, gt_p])]))
    gallery = np.vstack(rows)
    # header
    hdr = np.full((30, gallery.shape[1], 3), 50, np.uint8)
    cv2.putText(hdr, "face (input)        reconstruction (render|coarse)        actual screen (GT)",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    out = np.vstack([hdr, gallery])
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.figures_dir / "reconstruction_gallery.png"
    cv2.imwrite(str(path), out)
    print(f"[reconstruct] saved {path}  ({n} samples, {nref} references)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gallery", action="store_true",
                    help="build a val-set reconstruction comparison grid")
    args = ap.parse_args()
    if args.gallery:
        build_gallery()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
