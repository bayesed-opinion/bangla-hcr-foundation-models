"""Compare the v4 and v5 speck filters (src/preprocess.py) on raw images of one dataset.

Re-processes every image (or a random sample) both ways and reports how many canonical 28x28 images
change, by how much, and the QC rates (near-empty ink < 0.01, blob > 0.30) under each version.

  python scripts/compare_preprocess.py aibangla [--n 3000]
  python scripts/compare_preprocess.py banglalekha --n 0      # 0 = every image
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import canonicalise  # noqa: E402
from src.paths import DATA  # noqa: E402

ARCHIVE = {"banglalekha": ("banglalekha/BanglaLekha-Isolated.zip", False),
           "ekush": ("ekush/dataset.zip", False),
           "aibangla": ("aibangla/basic_characters.zip", True)}
_zip = None


def _init(path):
    global _zip
    _zip = zipfile.ZipFile(path)


def _work(args):
    names, cleanup = args
    out = []
    for n in names:
        raw = np.array(Image.open(io.BytesIO(_zip.read(n))))
        a = canonicalise(raw, photo_cleanup=cleanup, rescue=False)
        b = canonicalise(raw, photo_cleanup=cleanup, rescue=True)
        out.append((a, b))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rel, cleanup = ARCHIVE[a.dataset]
    d = np.load(DATA / f"{a.dataset}.npz") if a.dataset != "aibangla" else np.load(DATA / "aibangla_v4_dotloss.npz")
    files = d["files"]
    idx = np.arange(len(files)) if a.n == 0 else np.random.default_rng(0).choice(len(files), a.n, replace=False)
    chunks = [(list(files[idx[i:i + 500]]), cleanup) for i in range(0, len(idx), 500)]
    res = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(ROOT / "data" / "raw" / rel),)) as ex:
        for r in ex.map(_work, chunks):
            res += r
    v4 = np.stack([r[0] for r in res]).astype(np.int16)
    v5 = np.stack([r[1] for r in res]).astype(np.int16)
    same_as_stored = (v4 == d["images"][idx]).all(axis=(1, 2)).mean()
    diff = np.abs(v4 - v5).reshape(len(idx), -1)
    changed = (diff.max(1) > 0)
    ink4, ink5 = (v4 > 64).mean((1, 2)), (v5 > 64).mean((1, 2))
    lab = d["labels"][idx]
    print(f"{a.dataset}: {len(idx)} images; v4 recomputed == stored array for {100 * same_as_stored:.2f}%")
    print(f"changed by v5: {changed.sum()} ({100 * changed.mean():.2f}%); among changed, mean |diff| "
          f"{diff[changed].mean() if changed.any() else 0:.1f}/255, max pixel diff median "
          f"{np.median(diff[changed].max(1)) if changed.any() else 0:.0f}")
    for name, ink in (("v4", ink4), ("v5", ink5)):
        print(f"  {name}: near-empty (<0.01) {100 * (ink < 0.01).mean():.2f}%, blob (>0.30) {100 * (ink > 0.30).mean():.2f}%, "
              f"median ink {np.median(ink):.3f}")
    if changed.any():
        top = np.bincount(lab[changed], minlength=50) / np.maximum(np.bincount(lab, minlength=50), 1)
        order = np.argsort(-top)[:8]
        from src.classes import CHARS
        print("  classes most often changed: " + ", ".join(f"{CHARS[k]} {100 * top[k]:.0f}%" for k in order))
    np.savez_compressed(ROOT / "runs" / "checks" / f"compare_{a.dataset}.npz", idx=idx, v4=v4.astype(np.uint8),
                        v5=v5.astype(np.uint8), changed=changed)


if __name__ == "__main__":
    main()
