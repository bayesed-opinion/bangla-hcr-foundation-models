"""Does preprocessing erase the nukta dot (ড়, ঢ়, য়) in AIBangla?

For AIBangla test images of the dotted letters and their dotless partners, re-run the canonical
preprocessing up to the speck filter (src/preprocess.py) and record every connected component it
removes that is bigger than pure noise and lies BELOW the kept ink (where the nukta sits).
If dotted letters lose such a component far more often than their partners, the filter is erasing dots.

  python scripts/check_dots.py            # -> printed table + notes/figures/dot_check.png
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import preprocess as P  # noqa: E402
from src.classes import CHARS, ROMAN  # noqa: E402
from src.paths import DATA  # noqa: E402

PAIRS = [(23, 43), (24, 44), (36, 45)]   # ড/ড়, ঢ/ঢ়, য/য়
MIN_REAL = 0.0002                        # components smaller than this fraction of the image: true noise


def binary_mask(img: np.ndarray) -> np.ndarray:
    """The photo_cleanup branch of canonicalise(), up to (not including) the speck filter."""
    g = P.to_gray(img)
    if np.median(g) < 127:
        g = 255 - g
    flat = cv2.GaussianBlur(P.flatten_background(g), (3, 3), 0)
    block = max(15, (min(g.shape) // 8) | 1)
    local = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, P.ADAPT_C)
    _, glob = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = local & glob
    binary[P.box_line_mask(binary) > 0] = 0
    return P.drop_border_lines(binary)


def removed_below(binary: np.ndarray, rescue: bool) -> list[dict]:
    """components the speck filter drops (but bigger than MIN_REAL) that sit below the kept ink's middle."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(binary, connectivity=8)
    kept = P.speck_filter(binary, rescue)
    if not kept.any():
        return []
    dropped = np.zeros(n, bool)
    dropped[1:] = [not kept[lab == i].any() for i in range(1, n)]
    ys, xs = np.nonzero(kept)
    y_mid, y1, x0, x1 = (ys.min() + ys.max()) / 2, ys.max(), xs.min(), xs.max()
    h = ys.max() - ys.min() + 1
    out = []
    for i in np.flatnonzero(dropped):
        a = st[i, cv2.CC_STAT_AREA]
        cy, cx = cen[i][1], cen[i][0]
        if a >= MIN_REAL * binary.size and cy > y_mid and cy < y1 + 0.5 * h and x0 - 0.2 * h < cx < x1 + 0.2 * h:
            out.append({"area": int(a), "frac": a / binary.size})
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=2, help="0 train, 1 validation, 2 test")
    args = ap.parse_args()
    d = np.load(DATA / "aibangla.npz")
    te = np.flatnonzero(d["split"] == args.split)
    zf = zipfile.ZipFile(ROOT / "data" / "raw" / "aibangla" / "basic_characters.zip")
    rng = np.random.default_rng(0)
    res, examples = {}, {}
    for pair in PAIRS:
        for k in pair:
            idx = te[d["labels"][te] == k]
            hits, areas, hits_new = 0, [], 0
            for i in idx:
                raw = np.array(Image.open(io.BytesIO(zf.read(d["files"][i]))))
                b = binary_mask(raw)
                hits_new += bool(removed_below(b, rescue=True))
                r = removed_below(b, rescue=False)
                if r:
                    hits += 1
                    areas += [x["frac"] for x in r]
                    if k in (43, 44, 45) and len(examples.setdefault(k, [])) < 4 and rng.random() < 0.5:
                        examples[k].append((raw, d["images"][i], P.canonicalise(raw, photo_cleanup=True)))
            res[k] = (len(idx), hits, np.median(areas) if areas else np.nan, hits_new)
    print(f"split {args.split}; speck threshold {P.MIN_SPECK_FRAC:.2%} of image area; counted: removed components "
          f">= {MIN_REAL:.2%} lying below the character's middle\n")
    print("| class | test images | lost a mark below, v4 filter | median size (% of image) | lost, v5 filter |\n"
          "|---|---|---|---|---|")
    for pair in PAIRS:
        for k in pair:
            n, h, a, h5 = res[k]
            print(f"| {CHARS[k]} ({ROMAN[k]}) | {n} | {h} ({100 * h / n:.1f}%) | {100 * a:.3f} | {h5} ({100 * h5 / n:.1f}%) |")
    # figure: raw photo vs canonical 28x28, for dotted letters that lost a component
    rows = [(k, ex) for k in (43, 44, 45) for ex in examples.get(k, [])]
    if rows and args.split == 2:
        fig, axes = plt.subplots(3, len(rows), figsize=(1.6 * len(rows), 5.0))
        for j, (k, (raw, canon, canon5)) in enumerate(rows):
            axes[0, j].imshow(raw, cmap="gray")
            axes[0, j].set_title(ROMAN[k], fontsize=8)
            axes[1, j].imshow(canon, cmap="gray", vmin=0, vmax=255)
            axes[2, j].imshow(canon5, cmap="gray", vmin=0, vmax=255)
            for ax in axes[:, j]:
                ax.set_xticks([])
                ax.set_yticks([])
        axes[0, 0].set_ylabel("raw photo", fontsize=8)
        axes[1, 0].set_ylabel("v4 28×28", fontsize=8)
        axes[2, 0].set_ylabel("v5 (fixed)", fontsize=8)
        fig.tight_layout()
        fig.savefig(ROOT / "notes" / "figures" / "dot_check.png", dpi=150, facecolor="white")
        print("\nwrote notes/figures/dot_check.png")


if __name__ == "__main__":
    main()
