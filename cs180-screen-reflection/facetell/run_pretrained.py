"""Run the released FaceTell models (tier 1 + tier 2 + their label correction).

    python -m facetell.run_pretrained                       # their sample crops, scored
    python -m facetell.run_pretrained --flat data/frames    # any <label>/*.png folder, unscored

Scored mode expects <faces>/<Category>/<App>/*.png (from extract_sample_faces) and
writes outputs/facetell/sample_predictions.csv + sample_summary.json.

Two things the release leaves ambiguous are measured here rather than assumed:
  * tier-1 class order: the released train and test scripts disagree (they swap
    "Web Applications" and "Video Conferencing"); both are scored.
  * tier-2 class order: only the test script's order is given; alongside it we report
    the best one-to-one relabelling as an UPPER BOUND, clearly marked as such.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from .ft_common import (CATEGORY_APPS, DEFAULT_ARTIFACT, T1_ORDER_TEST, T1_ORDER_TRAIN,
                        find_checkpoint, load_checkpoint, predict_logits, their_modules)

CORRECTION = dict(sigma_s=0.90, Ts=10, sigma_e=0.1, Te=10)   # their Config values
ROOT = Path(__file__).resolve().parents[1]


def frame_no(p: Path) -> int:
    m = re.search(r"_(\d+)\.png$", p.name)
    return int(m.group(1)) if m else 0


def correct(idx: np.ndarray, k: int, fn) -> np.ndarray:
    if len(idx) == 0:
        return idx
    return np.argmax(fn(np.eye(k, dtype=int)[idx], **CORRECTION), axis=1)


def best_assignment_acc(cm: np.ndarray) -> float:
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-cm)
    return float(cm[r, c].sum() / max(cm.sum(), 1))


def scored(args, CBAM, corr_fn) -> None:
    cats = [c for c in CATEGORY_APPS if (args.faces / c).is_dir()]
    items = []                                   # (path, category, app), video order then time
    for c in cats:
        for a in CATEGORY_APPS[c]:
            items += [(p, c, a) for p in sorted((args.faces / c / a).glob("*.png"), key=frame_no)]
    # chronological inside each category video
    items.sort(key=lambda t: (cats.index(t[1]), frame_no(t[0])))
    paths = [t[0] for t in items]
    print(f"{len(items)} crops in {len(cats)} categories")

    t1 = load_checkpoint(find_checkpoint(args.artifact, "Category"), CBAM)
    raw1 = predict_logits(t1, paths, size=args.size).argmax(1)
    cor1 = correct(raw1, 6, corr_fn)

    true_cat = np.array([t[1] for t in items])
    cm1 = np.zeros((len(cats), 6), int)
    for c, p in zip(true_cat, raw1):
        cm1[cats.index(c), p] += 1
    print("\ntier-1 raw: rows = true category, columns = predicted class index 0..5")
    for c, row in zip(cats, cm1):
        print(f"  {c:22s} {row.tolist()}")

    summary = {"n": len(items), "frames_per_category": {c: int((true_cat == c).sum()) for c in cats}}
    orders = {"test_script_order": T1_ORDER_TEST, "train_script_order": T1_ORDER_TRAIN}
    for name, order in orders.items():
        ra = float(np.mean([order[p] == c for p, c in zip(raw1, true_cat)]))
        ca = float(np.mean([order[p] == c for p, c in zip(cor1, true_cat)]))
        summary[f"tier1_acc_raw__{name}"] = ra
        summary[f"tier1_acc_corrected__{name}"] = ca
        print(f"tier-1 accuracy with {name:18s}: raw {ra:.3f}   after label correction {ca:.3f}")
    order = max(orders.values(), key=lambda o: np.mean([o[p] == c for p, c in zip(raw1, true_cat)]))
    summary["tier1_order_used"] = order
    pred_cat_raw = np.array([order[p] for p in raw1]); pred_cat = np.array([order[p] for p in cor1])
    summary["tier1_per_category_raw"] = {c: float((pred_cat_raw[true_cat == c] == c).mean()) for c in cats}

    # ---- tier 2 ----
    rows = [dict(file=p.name, true_category=c, true_app=a, tier1_raw=pr, tier1_corrected=pc)
            for (p, c, a), pr, pc in zip(items, pred_cat_raw, pred_cat)]
    t2_summary = {}
    for cat, apps in CATEGORY_APPS.items():
        if cat == "Video Conferencing" or cat not in cats:
            continue
        net = load_checkpoint(find_checkpoint(args.artifact, cat.split()[0]), CBAM)
        # (a) oracle routing: every frame whose TRUE category is `cat`
        idx = [i for i, t in enumerate(items) if t[1] == cat]
        raw2 = predict_logits(net, [paths[i] for i in idx], size=args.size).argmax(1)
        cor2 = correct(raw2, len(apps), corr_fn)
        true2 = np.array([apps.index(items[i][2]) for i in idx])
        cm = np.zeros((len(apps), len(apps)), int)
        for t, p in zip(true2, raw2):
            cm[t, p] += 1
        t2_summary[cat] = dict(n=len(idx), acc_raw=float((raw2 == true2).mean()),
                               acc_corrected=float((cor2 == true2).mean()),
                               acc_raw_best_relabelling_UPPER_BOUND=best_assignment_acc(cm),
                               confusion_true_by_predicted=cm.tolist(), apps=apps)
        print(f"\ntier-2 [{cat}] (frames routed by TRUE category) raw {t2_summary[cat]['acc_raw']:.3f}  "
              f"corrected {t2_summary[cat]['acc_corrected']:.3f}  "
              f"best-relabelling upper bound {t2_summary[cat]['acc_raw_best_relabelling_UPPER_BOUND']:.3f}")
        for a, row in zip(apps, cm):
            print(f"  {a:16s} {row.tolist()}")
        for j, i in enumerate(idx):
            rows[i]["tier2_raw_oracle_route"] = apps[raw2[j]]
            rows[i]["tier2_corrected_oracle_route"] = apps[cor2[j]]
    summary["tier2"] = t2_summary

    # end-to-end app accuracy: tier-1 (corrected) must be right AND tier-2 (corrected) right
    e2e = []
    for r in rows:
        if r["true_category"] == "Video Conferencing":
            e2e.append(r["tier1_corrected"] == "Video Conferencing")
        else:
            e2e.append(r["tier1_corrected"] == r["true_category"]
                       and r.get("tier2_corrected_oracle_route") == r["true_app"])
    summary["end_to_end_app_accuracy_corrected"] = float(np.mean(e2e))
    n_apps = sum(len(v) for v in CATEGORY_APPS.values())
    print(f"\nend-to-end app accuracy (corrected, {n_apps} classes): {summary['end_to_end_app_accuracy_corrected']:.3f}")

    out = ROOT / "outputs" / "facetell"; out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "file", k))
    with open(out / f"{args.tag}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(out / f"{args.tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {out / (args.tag + '_summary.json')}")


def flat(args, CBAM, corr_fn) -> None:
    """Unscored: what do their models say about frames from apps they never saw?"""
    order = T1_ORDER_TRAIN if args.t1_order == "train" else T1_ORDER_TEST
    t1 = load_checkpoint(find_checkpoint(args.artifact, "Category"), CBAM)
    t2 = {c: load_checkpoint(find_checkpoint(args.artifact, c.split()[0]), CBAM)
          for c in CATEGORY_APPS if c != "Video Conferencing"}
    result = {}
    for d in sorted(p for p in args.flat.iterdir() if p.is_dir()):
        paths = sorted(d.glob("*.png"))
        if not paths:
            continue
        raw1 = predict_logits(t1, paths, size=args.size).argmax(1)
        cats = [order[i] for i in raw1]
        dist = {c: cats.count(c) for c in order if cats.count(c)}
        apps = {}
        for c in set(cats):
            if c == "Video Conferencing":
                continue
            sub = [p for p, cc in zip(paths, cats) if cc == c]
            pred = predict_logits(t2[c], sub, size=args.size).argmax(1)
            for i in pred:
                apps[f"{c} / {CATEGORY_APPS[c][i]}"] = apps.get(f"{c} / {CATEGORY_APPS[c][i]}", 0) + 1
        result[d.name] = dict(n=len(paths), category=dist,
                              top_apps=dict(sorted(apps.items(), key=lambda kv: -kv[1])[:5]))
        print(f"\n{d.name}  (n={len(paths)})")
        for c, n in sorted(dist.items(), key=lambda kv: -kv[1]):
            print(f"  {c:22s} {n:4d}  {n / len(paths):.0%}")
        print("  top apps:", result[d.name]["top_apps"])
    out = ROOT / "outputs" / "facetell"; out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{args.tag}_summary.json", "w") as f:
        json.dump(result, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    ap.add_argument("--faces", type=Path, default=DEFAULT_ARTIFACT.parent / "faces")
    ap.add_argument("--flat", type=Path, default=None, help="<label>/*.png folder to label, unscored")
    ap.add_argument("--t1-order", choices=["test", "train"], default="test")
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    args.tag = args.tag or ("flat" if args.flat else "sample")
    CBAM, corr_fn = their_modules(args.artifact)
    (flat if args.flat else scored)(args, CBAM, corr_fn)


if __name__ == "__main__":
    main()
