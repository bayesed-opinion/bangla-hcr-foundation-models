"""Stroke-width normalisation ablation: original (runs/v5) vs stroke-normalised (runs/sw), full data.

For every system with predictions in both folders (probes; CNN and fine-tuned models, seeds pooled
by averaging per-seed accuracy), reports per train->test pair the accuracy change and a 95% CI from a
paired bootstrap over test-set clusters (writers for BanglaLekha/Ekush, images for AIBangla), plus
summaries (mean in-domain, mean cross-dataset, scans->AIBangla).
Outputs: runs/sw/tables/stroke_ablation.md, .csv
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_probes import clusters  # noqa: E402
from src.paths import DATA, DATASETS  # noqa: E402

V5, SW = ROOT / "runs" / "v5", ROOT / "runs" / "sw"
NAMES = {"banglalekha": "BL", "ekush": "Ek", "aibangla": "AI"}
B = 2000


def preds(folder: Path, system: str, tds: str) -> list[dict]:
    one = folder / "preds" / f"{system}__{tds}.npz"
    files = [one] if one.exists() else sorted((folder / "preds").glob(f"{system}__{tds}__s*.npz"))
    return [dict(np.load(f)) for f in files]


def main() -> None:
    systems = sorted({f.stem.split("__")[0] for f in (SW / "preds").glob("*.npz")})
    y, cl = {}, {}
    for ds in DATASETS:
        d = np.load(DATA / f"{ds}.npz")
        te = np.flatnonzero(d["split"] == 2)
        y[ds], cl[ds] = d["labels"][te], clusters(ds, te)
    rng = np.random.default_rng(0)
    draws = {ds: rng.integers(0, cl[ds].max() + 1, size=(B, cl[ds].max() + 1)) for ds in DATASETS}
    rows = []
    for s in systems:
        for tds, eds in itertools.product(DATASETS, DATASETS):
            a, b = preds(V5, s, tds), preds(SW, s, tds)
            if not a or not b:
                continue
            ca = np.mean([p[f"pred_{eds}"] == y[eds] for p in a], axis=0)   # per-image accuracy, seeds averaged
            cb = np.mean([p[f"pred_{eds}"] == y[eds] for p in b], axis=0)
            k = cl[eds].max() + 1
            n = np.bincount(cl[eds], minlength=k).astype(float)
            diff = np.bincount(cl[eds], weights=cb - ca, minlength=k)
            w = np.stack([np.bincount(dr, minlength=k) for dr in draws[eds]]).astype(float)
            boot = (w @ diff) / (w @ n)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"system": s, "train": tds, "test": eds, "orig": ca.mean(), "sw": cb.mean(),
                         "delta": cb.mean() - ca.mean(), "ci_lo": lo, "ci_hi": hi, "n_seeds": len(a)})
    df = pd.DataFrame(rows)
    (SW / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(SW / "tables" / "stroke_ablation.csv", index=False)
    md = ["Stroke-width normalisation, full training data: accuracy change (normalised − original, points) "
          "with 95% CI (paired bootstrap over writers / images). * = CI excludes 0.\n",
          "| system | mean in-domain | mean cross-dataset | scans → AIBangla | AIBangla → scans |", "|---|---|---|---|---|"]
    for s, g in df.groupby("system", sort=False):
        ind = g[g.train == g.test]
        cr = g[g.train != g.test]
        to_ai = g[(g.test == "aibangla") & (g.train != "aibangla")]
        from_ai = g[(g.train == "aibangla") & (g.test != "aibangla")]

        def cell(x):
            sig = sum((r.ci_lo > 0) or (r.ci_hi < 0) for r in x.itertuples())
            return (f"{100 * x.orig.mean():.1f} → {100 * x.sw.mean():.1f} ({100 * x.delta.mean():+.1f}; "
                    f"{sig}/{len(x)} pairs significant)")
        md.append(f"| {s} | {cell(ind)} | {cell(cr)} | {cell(to_ai)} | {cell(from_ai)} |")
    md.append("\nPer pair (points, 95% CI):\n")
    md += [f"- {r.system} {NAMES[r.train]}→{NAMES[r.test]}: {100 * r.orig:.1f} → {100 * r.sw:.1f}, "
           f"{100 * r.delta:+.2f} [{100 * r.ci_lo:+.2f}, {100 * r.ci_hi:+.2f}]{'*' if r.ci_lo > 0 or r.ci_hi < 0 else ''}"
           for r in df.itertuples()]
    (SW / "tables" / "stroke_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:3 + df.system.nunique()]))


if __name__ == "__main__":
    main()
