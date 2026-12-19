"""Before/after figure for the canonical preprocessing (notes/figures/preprocessing_preview.png).

AIBangla (photographed forms) gets 3x more samples because it is the hard case.
"""
import io
import random
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import canonicalise  # noqa: E402

RAW = ROOT / "data" / "raw"
# name: (archive, basic-class folders, photo_cleanup, number of sample rows)
SPECS = {
    "BanglaLekha": ("banglalekha/BanglaLekha-Isolated.zip", {str(i) for i in range(1, 51)}, False, 1),
    "Ekush": ("ekush/dataset.zip", {str(i) for i in range(10, 60)}, False, 1),
    "AIBangla": ("aibangla/basic_characters.zip", {str(i) for i in range(1, 51)}, True, 3),
}
N = 12
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
random.seed(seed)

total_rows = 2 * sum(s[3] for s in SPECS.values())
fig, axes = plt.subplots(total_rows, N, figsize=(N * 1.0, total_rows * 1.05))
row = 0
for name, (rel, classes, cleanup, nrows) in SPECS.items():
    z = zipfile.ZipFile(RAW / rel)
    files = [n for n in z.namelist() if n.lower().endswith((".png", ".jpg")) and n.split("/")[-2] in classes]
    picks = random.sample(files, N * nrows)
    for r in range(nrows):
        for j, f in enumerate(picks[r * N:(r + 1) * N]):
            raw = np.array(Image.open(io.BytesIO(z.read(f))))
            out = canonicalise(raw, photo_cleanup=cleanup)
            for k, (im, tag) in enumerate([(raw, "raw"), (out, "28x28")]):
                ax = axes[row + k, j]
                ax.imshow(im, cmap=None if im.ndim == 3 else "gray")
                ax.set_xticks([]); ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(f"{name}\n{tag}", fontsize=7)
        row += 2
fig.tight_layout()
out = ROOT / "notes" / "figures" / "preprocessing_preview.png"
fig.savefig(out, dpi=75)
print("wrote", out)
