"""The reconstruction<->classification handoff curve.

As the confidence threshold tau rises, the system RENDERS less often but is more
often right when it does. This quantifies exactly where it should stop trying to
reconstruct and fall back to a coarse guess — the core claim of the project.

    python -m src.crossover

Writes outputs/figures/crossover.png and prints an operating-point table.
Definitions (on the val set):
  coverage(tau)  = fraction of frames the gate RENDERS (conf>=tau, margin ok, refs exist)
  precision(tau) = among rendered frames, fraction whose predicted app is correct
  yield(tau)     = coverage*precision = fraction of ALL frames rendered correctly
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import load_config
from .dataset import make_datasets
from .reconstruct import ReconEngine

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def collect(eng, val_ds):
    """Return arrays: top1_idx, conf, margin, true_idx, has_ref(for pred)."""
    loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    tops, confs, margins, trues, hasref = [], [], [], [], []
    ref_present = {i: len(eng.refs.get(lab, [])) > 0 for i, lab in enumerate(eng.labels)}
    with torch.no_grad():
        for face, label, _, _ in loader:
            probs = torch.softmax(eng.net(face)["app"], 1).numpy()
            order = np.argsort(probs, axis=1)[:, ::-1]
            t1 = order[:, 0]
            c1 = probs[np.arange(len(probs)), t1]
            c2 = probs[np.arange(len(probs)), order[:, 1]] if probs.shape[1] > 1 else np.zeros_like(c1)
            tops.append(t1); confs.append(c1); margins.append(c1 - c2)
            trues.append(label.numpy())
            hasref.append(np.array([ref_present[int(i)] for i in t1]))
    return (np.concatenate(tops), np.concatenate(confs), np.concatenate(margins),
            np.concatenate(trues), np.concatenate(hasref))


def main():
    cfg = load_config()
    eng = ReconEngine(cfg)
    _, val_ds, _ = make_datasets(cfg)
    if len(val_ds) == 0:
        raise SystemExit("Val set empty — capture + train first.")
    nref = sum(len(v) for v in eng.refs.values())
    if nref == 0:
        print("[crossover] NOTE: no references -> coverage will be 0 at all tau. "
              "Run `python -m src.references` to enable rendering.")

    top1, conf, margin, true, hasref = collect(eng, val_ds)
    base_acc = float(np.mean(top1 == true))  # pure classification accuracy (tau=0)
    margin_min = eng.margin_min

    taus = np.linspace(0, 1, 51)
    cov, prec, yld = [], [], []
    for tau in taus:
        rendered = (conf >= tau) & (margin >= margin_min) & hasref
        c = float(np.mean(rendered))
        if rendered.sum() > 0:
            p = float(np.mean(top1[rendered] == true[rendered]))
        else:
            p = float("nan")
        cov.append(c); prec.append(p); yld.append(c * (p if p == p else 0.0))
    cov, prec, yld = np.array(cov), np.array(prec), np.array(yld)

    # operating point from config
    op = eng.tau
    rendered = (conf >= op) & (margin >= margin_min) & hasref
    op_cov = float(np.mean(rendered))
    op_prec = float(np.mean(top1[rendered] == true[rendered])) if rendered.sum() else float("nan")

    print(f"pure classification accuracy (no gate): {base_acc:.3f}  (n={len(true)})")
    print(f"references present: {nref}")
    print(f"\noperating tau={op:.2f}, margin_min={margin_min:.2f}:")
    print(f"  coverage (rendered)      : {op_cov:.3f}")
    print(f"  precision (render right) : {op_prec:.3f}")
    print(f"  coarse fallback fraction : {1-op_cov:.3f}")
    print("\n tau   coverage  precision  yield")
    for t, c, p, y in zip(taus, cov, prec, yld):
        if abs((t * 100) % 10) < 1e-6:  # every 0.1
            print(f" {t:.2f}   {c:7.3f}  {p:9.3f}  {y:6.3f}")

    if plt is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        ax.plot(taus, cov, label="coverage (fraction rendered)", lw=2)
        ax.plot(taus, prec, label="precision (rendered app correct)", lw=2)
        ax.plot(taus, yld, label="yield = coverage x precision", lw=2, ls="--")
        ax.axvline(op, color="gray", ls=":", lw=1)
        ax.text(op + 0.01, 0.05, f"operating tau={op:.2f}", color="gray", fontsize=8)
        ax.axhline(base_acc, color="k", ls=":", lw=1)
        ax.text(0.02, base_acc + 0.01, f"classify-only acc={base_acc:.2f}", fontsize=8)
        ax.set_xlabel("confidence threshold  tau")
        ax.set_ylabel("fraction")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title("Reconstruct <-> classify handoff")
        ax.legend(fontsize=8, loc="center left")
        fig.tight_layout()
        path = cfg.figures_dir / "crossover.png"
        fig.savefig(path, dpi=140); plt.close(fig)
        print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
