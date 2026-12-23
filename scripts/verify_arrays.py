"""Independent checks of data/processed/*.npz, plus the dataset figure.

Checks: shapes/dtypes, label range, no writer in two splits, every class in every
split, QC-excluded items have split -1, split CSVs match the arrays.
Figure: notes/figures/dataset_samples.png, the same 10 characters from each dataset
(canonical 28x28 test-split images), with the glyph shown alongside.
"""
import csv
import gzip
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
NAMES = {"banglalekha": "BanglaLekha", "ekush": "Ekush", "aibangla": "AIBangla"}

ok = True


def check(cond: bool, msg: str) -> None:
    global ok
    print(("  PASS " if cond else "  FAIL ") + msg)
    ok &= bool(cond)


data = {}
for key in NAMES:
    d = dict(np.load(P / f"{key}.npz", allow_pickle=False))
    data[key] = d
    n = len(d["labels"])
    print(f"== {key}: {n} images, {d['images'].nbytes / 1e6:.0f} MB uncompressed")
    check(d["images"].shape == (n, 28, 28) and d["images"].dtype == np.uint8, "images (N,28,28) uint8")
    check(d["labels"].min() == 0 and d["labels"].max() == 49, "labels in 0..49")
    check(np.all(d["split"][~d["qc"]] == -1) and np.all(d["split"][d["qc"]] >= 0), "QC-excluded <=> split -1")
    for s in range(3):
        check(len(np.unique(d["labels"][d["split"] == s])) == 50, f"split {s} has all 50 classes")
    if d["groups"][0] != "":
        sets = [set(d["groups"][d["split"] == s]) for s in range(3)]
        check(not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]),
              "no writer appears in two splits")
    with gzip.open(ROOT / "splits" / f"{key}_splits.csv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == n and all(r["file"] == fn and int(r["split"]) == s
                                 for r, fn, s in zip(rows, d["files"], d["split"])), "split CSV matches arrays")
    check(len(np.unique(d["files"])) == n, "no duplicate files")

# figure: 10 characters x 3 datasets x 6 samples
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classes import FONT  # noqa: E402
font = font_manager.FontProperties(fname=str(FONT), size=18)
glyphs = "অ আ ই ঈ উ ঊ ঋ এ ঐ ও ঔ ক খ গ ঘ ঙ চ ছ জ ঝ ঞ ট ঠ ড ঢ ণ ত থ দ ধ ন প ফ ব ভ ম য র ল শ ষ স হ ড় ঢ় য় ৎ ং ঃ ঁ".split()
assert len(glyphs) == 50
show = [0, 7, 11, 16, 21, 28, 35, 42, 46, 49]
rng = np.random.default_rng(0)
k = 6
fig, axes = plt.subplots(len(show), 1 + k * 3, figsize=((1 + k * 3) * 0.55, len(show) * 0.6))
for r, c in enumerate(show):
    axes[r, 0].text(0.5, 0.5, glyphs[c], fontproperties=font, ha="center", va="center")
    axes[r, 0].axis("off")
    for j, key in enumerate(NAMES):
        d = data[key]
        idx = rng.choice(np.flatnonzero((d["labels"] == c) & (d["split"] == 2)), k, replace=False)
        for s, i in enumerate(idx):
            ax = axes[r, 1 + j * k + s]
            ax.imshow(d["images"][i], cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
            if r == 0 and s == 0:
                ax.set_title(NAMES[key], fontsize=9, loc="left")
fig.subplots_adjust(wspace=0.05, hspace=0.08, left=0.01, right=0.99, top=0.93, bottom=0.01)
out = ROOT / "notes" / "figures" / "dataset_samples.png"
fig.savefig(out, dpi=110)
print("wrote", out)
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
