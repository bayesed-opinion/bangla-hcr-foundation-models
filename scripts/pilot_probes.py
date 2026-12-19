"""Pilot: choose input polarity and pooled representation before the full runs.

BanglaLekha pilot subset: probes trained on 60/class (train split); the 40/class val
images are split in half: 20/class choose weight decay, the other 20/class score it.
Writes runs/pilot_probes.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.backbones import SPECS  # noqa: E402
from src.probe import fit_probe, metrics, pooled  # noqa: E402

d = np.load(ROOT / "data" / "processed" / "banglalekha.npz")
rows = []
for mk in SPECS:
    for inv in (0, 1):
        p = ROOT / "features" / f"pilot_inv{inv}" / mk / "banglalekha.npz"
        if not p.exists():
            continue
        f = dict(np.load(p))
        idx = f["idx"]
        y, s = d["labels"][idx], d["split"][idx]
        rng = np.random.default_rng(0)
        va = np.flatnonzero(s == 1)
        sel = np.zeros(len(idx), bool)
        for c in range(50):  # half of each class's val images for weight-decay selection
            vc = va[y[va] == c]
            sel[rng.choice(vc, size=len(vc) // 2, replace=False)] = True
        tr, va_sel, va_score = s == 0, sel, (s == 1) & ~sel
        pools = ["gap"] if "gap" in f else ["cls", "mean", "cat"]
        for pool in pools:
            X = pooled(f, pool)
            r = fit_probe(X[tr], y[tr], X[va_sel], y[va_sel])
            m = metrics(y[va_score], r.predict(X[va_score]))
            rows.append({"model": mk, "invert": inv, "pool": pool, "dim": X.shape[1],
                         "wd": r.wd, "acc": round(m["acc"], 4), "macro_f1": round(m["macro_f1"], 4)})
            print(rows[-1], flush=True)

out = ROOT / "runs" / "pilot_probes.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", out)
