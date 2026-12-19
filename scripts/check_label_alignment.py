"""Visual check that class k means the same character in every dataset.

Renders, for each of the 50 basic characters, the expected glyph (from Ekush's
metaData_img.csv) next to 6 random samples from each dataset. Reads straight from
the downloaded zip archives, so it works before extraction.

Output: notes/figures/label_alignment_{01-25,26-50}.png
"""
import csv
import io
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "notes" / "figures"
N_SAMPLES = 6
random.seed(0)

# Candidate mapping to check: basic character i (0..49) in each dataset's own labels.
CANDIDATE = {
    "BanglaLekha": ("banglalekha/BanglaLekha-Isolated.zip", lambda i: str(i + 1)),   # folders 1..50
    "AIBangla": ("aibangla/basic_characters.zip", lambda i: str(i + 1)),             # folders 1..50
    "Ekush": ("ekush/dataset.zip", lambda i: str(i + 10)),                           # folders 10..59
}


def index_zip(path: Path) -> dict[str, list[str]]:
    by_class = defaultdict(list)
    for n in zipfile.ZipFile(path).namelist():
        if n.lower().endswith((".png", ".jpg", ".jpeg")):
            by_class[n.split("/")[-2]].append(n)
    return by_class


def main() -> None:
    rows = list(csv.reader(open(RAW / "ekush" / "metaData_img.csv", encoding="utf-8-sig")))[1:]
    glyph = {int(r[0]): r[1].strip() for r in rows}
    expected = [glyph[i + 10] for i in range(50)]

    zips, idx = {}, {}
    for name, (rel, _) in CANDIDATE.items():
        zips[name] = zipfile.ZipFile(RAW / rel)
        idx[name] = index_zip(RAW / rel)

    font = font_manager.FontProperties(fname="C:/Windows/Fonts/Nirmala.ttc", size=22)
    OUT.mkdir(parents=True, exist_ok=True)
    ncols = 1 + N_SAMPLES * len(CANDIDATE)
    for start in (0, 25):
        fig, axes = plt.subplots(25, ncols, figsize=(ncols * 0.75, 25 * 0.8))
        for r, i in enumerate(range(start, start + 25)):
            ax = axes[r, 0]
            ax.text(0.5, 0.5, expected[i], fontproperties=font, ha="center", va="center")
            ax.text(0.0, 0.5, f"{i + 1}", fontsize=7, ha="right", va="center")
            ax.axis("off")
            for d, (name, (_, label_of)) in enumerate(CANDIDATE.items()):
                files = idx[name][label_of(i)]
                for s, f in enumerate(random.sample(files, N_SAMPLES)):
                    img = Image.open(io.BytesIO(zips[name].read(f))).convert("L")
                    a = axes[r, 1 + d * N_SAMPLES + s]
                    a.imshow(img, cmap="gray")
                    a.axis("off")
                    if r == 0 and s == 0:
                        a.set_title(name, fontsize=9, loc="left")
        fig.subplots_adjust(wspace=0.05, hspace=0.1, left=0.03, right=0.99, top=0.97, bottom=0.01)
        out = OUT / f"label_alignment_{start + 1:02d}-{start + 25:02d}.png"
        fig.savefig(out, dpi=70)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()
