"""Quantitative QC of the canonical preprocessing.

For a random sample of each dataset's 50 basic classes, computes the ink fraction
(share of pixels > 64) of the canonical 28x28 image, reports its distribution, and
how many images fall outside the 0.5-99.5% range of the two clean scanned datasets.
Also renders the lowest / middle-low / highest ink AIBangla cases (the hard dataset)
to notes/figures/aibangla_outliers.png.

Usage: python scripts/qc_preprocessing.py [n_per_dataset=1500]
"""
import io
import random
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import canonicalise  # noqa: E402

RAW = ROOT / "data" / "raw"
SPECS = {
    "BanglaLekha": ("banglalekha/BanglaLekha-Isolated.zip", {str(i) for i in range(1, 51)}, False),
    "Ekush": ("ekush/dataset.zip", {str(i) for i in range(10, 60)}, False),
    "AIBangla": ("aibangla/basic_characters.zip", {str(i) for i in range(1, 51)}, True),
}


def main(n: int) -> None:
    random.seed(7)
    res, recs = {}, []
    for name, (rel, classes, cleanup) in SPECS.items():
        z = zipfile.ZipFile(RAW / rel)
        files = [f for f in z.namelist() if f.lower().endswith((".png", ".jpg")) and f.split("/")[-2] in classes]
        fr = []
        for f in random.sample(files, n):
            raw = np.array(Image.open(io.BytesIO(z.read(f))))
            v = float((canonicalise(raw, photo_cleanup=cleanup) > 64).mean())
            fr.append(v)
            if name == "AIBangla":
                recs.append((v, f))
        res[name] = np.array(fr)
        q = np.percentile(fr, [1, 5, 50, 95, 99])
        print(f"{name:12s} ink p1 {q[0]:.3f}  p5 {q[1]:.3f}  median {q[2]:.3f}  p95 {q[3]:.3f}  "
              f"p99 {q[4]:.3f}  max {max(fr):.3f}")
    ref = np.concatenate([res["BanglaLekha"], res["Ekush"]])
    lo, hi = np.percentile(ref, 0.5), np.percentile(ref, 99.5)
    print(f"clean-scan 0.5-99.5% range [{lo:.3f}, {hi:.3f}]")
    for k, a in res.items():
        print(f"  {k:12s} outside: {100 * np.mean((a > hi) | (a < lo)):.1f}%  "
              f"(high {100 * np.mean(a > hi):.1f}%, low {100 * np.mean(a < lo):.1f}%, "
              f"near-empty <0.01: {100 * np.mean(a < 0.01):.1f}%)")

    recs.sort()
    z = zipfile.ZipFile(RAW / SPECS["AIBangla"][0])
    groups = {"lowest ink": recs[:12], "p10-p20": recs[n // 10: n // 5: max(1, n // 120)][:12],
              "highest ink": recs[-12:]}
    fig, axes = plt.subplots(6, 12, figsize=(12, 6.6))
    for g, (title, items) in enumerate(groups.items()):
        for j, (v, f) in enumerate(items):
            raw = np.array(Image.open(io.BytesIO(z.read(f))))
            out = canonicalise(raw, photo_cleanup=True)
            axes[2 * g, j].imshow(raw, cmap=None if raw.ndim == 3 else "gray")
            axes[2 * g + 1, j].imshow(out, cmap="gray")
            axes[2 * g + 1, j].set_title(f"{v:.3f}", fontsize=7)
            for a in (axes[2 * g, j], axes[2 * g + 1, j]):
                a.set_xticks([]); a.set_yticks([])
        axes[2 * g, 0].set_ylabel(title, fontsize=8)
    fig.tight_layout()
    out = ROOT / "notes" / "figures" / "aibangla_outliers.png"
    fig.savefig(out, dpi=75)
    print("wrote", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
