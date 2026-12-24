"""Build stroke-width-normalised copies of the canonical arrays (ablation data).

  python scripts/build_stroke_norm.py --calibrate      # ink fraction per dataset for several pen radii
  python scripts/build_stroke_norm.py                  # -> data/processed_sw/<ds>.npz (+ preview figure)

Everything except `images` (labels, groups, files, qc, split) is copied unchanged, so splits, QC
exclusions and test sets are identical to the main experiments; only stroke width differs.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import DATA, DATASETS  # noqa: E402
from src.stroke import RADIUS, normalise_stroke  # noqa: E402

OUT = ROOT / "data" / "processed_sw"


def _chunk(args):
    imgs, radius = args
    return np.stack([normalise_stroke(im, radius) for im in imgs])


def convert(imgs: np.ndarray, radius: int, workers: int) -> np.ndarray:
    chunks = [(imgs[i:i + 2000], radius) for i in range(0, len(imgs), 2000)]
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(_chunk, chunks)))


def ink(x: np.ndarray) -> float:
    return float(np.median((x > 64).mean((1, 2))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--radius", type=int, default=RADIUS)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    data = {ds: dict(np.load(DATA / f"{ds}.npz")) for ds in DATASETS}
    if a.calibrate:
        rng = np.random.default_rng(0)
        sample = {ds: d["images"][rng.choice(np.flatnonzero(d["split"] >= 0), 3000, replace=False)]
                  for ds, d in data.items()}
        print("original median ink:", {ds: round(ink(x), 3) for ds, x in sample.items()})
        for r in (2, 3, 4, 5, 6):
            print(f"radius {r}:", {ds: round(ink(convert(x, r, a.workers)), 3) for ds, x in sample.items()})
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for ds, d in data.items():
        sw = convert(d["images"], a.radius, a.workers)
        np.savez_compressed(OUT / f"{ds}.npz", **{**d, "images": sw})
        ok = d["split"] >= 0
        print(f"{ds}: {len(sw)} images; median ink {ink(d['images'][ok]):.3f} -> {ink(sw[ok]):.3f}", flush=True)
    preview(data)


def preview(data) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(6, 10, figsize=(10, 6.4))
    for r, ds in enumerate(DATASETS):
        d = data[ds]
        sw = np.load(OUT / f"{ds}.npz")["images"]
        idx = rng.choice(np.flatnonzero(d["split"] == 2), 10, replace=False)
        for c, i in enumerate(idx):
            axes[2 * r, c].imshow(d["images"][i], cmap="gray", vmin=0, vmax=255)
            axes[2 * r + 1, c].imshow(sw[i], cmap="gray", vmin=0, vmax=255)
        axes[2 * r, 0].set_ylabel(f"{ds}\noriginal", fontsize=7)
        axes[2 * r + 1, 0].set_ylabel("normalised", fontsize=7)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Stroke-width normalisation: same characters before and after", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "notes" / "figures" / "stroke_norm_preview.png", dpi=150, facecolor="white")
    print("wrote notes/figures/stroke_norm_preview.png")


if __name__ == "__main__":
    main()
