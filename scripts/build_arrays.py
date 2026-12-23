"""Build the canonical 28x28 arrays and train/val/test splits for the 50 basic characters.

Usage:
    python scripts/build_arrays.py [banglalekha ekush aibangla] [--workers 10]

Outputs, per dataset:
    data/processed/<name>.npz with
        images  uint8 (N, 28, 28)  canonical images (white ink on black)
        labels  int16 (N,)         0..49, shared label space (0 = অ ... 49 = ঁ)
        groups  str   (N,)         writer/form ID ("" if unknown)
        files   str   (N,)         path inside the source archive
        ink     float32 (N,)       ink fraction of the canonical image
        qc      bool  (N,)         passes the QC rule (0.01 <= ink <= 0.30)
        split   int8  (N,)         0 train, 1 val, 2 test, -1 excluded by QC
    splits/<name>_splits.csv.gz    file,label,group,split  (small; meant to be released)

Splits: 70/15/15. Writer-disjoint (grouped by writer/form ID) for BanglaLekha and
Ekush; stratified random for AIBangla (no writer IDs). Fixed seed.
"""
from __future__ import annotations

import argparse
import gzip
import io
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import CANON, canonicalise  # noqa: E402

RAW, OUT, SPLITS = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "splits"
SEED = 20261219
QC_MIN, QC_MAX = 0.01, 0.30
FRACS = (0.70, 0.15, 0.15)


def bl_group(stem: str) -> str:
    # district_institution_gender_age_date_formserial_class -> one form = one writer
    return "_".join(stem.split("_")[:6])


def ekush_group(stem: str) -> str:
    # gender_hometown_age_education_serial; (gender, serial) identifies one form
    # (variant stems differ only by "-err"/"-mis" tags on the hometown field)
    p = stem.split("_")
    return f"{p[0]}_{p[-1]}"


DATASETS = {
    #  name: (archive, folder -> label (or None to skip), group fn, photo_cleanup)
    "banglalekha": ("banglalekha/BanglaLekha-Isolated.zip",
                    lambda d: int(d) - 1 if d.isdigit() and 1 <= int(d) <= 50 else None, bl_group, False),
    "ekush": ("ekush/dataset.zip",
              lambda d: int(d) - 10 if d.isdigit() and 10 <= int(d) <= 59 else None, ekush_group, False),
    "aibangla": ("aibangla/basic_characters.zip",
                 lambda d: int(d) - 1 if d.isdigit() and 1 <= int(d) <= 50 else None, None, True),
}

_zip = None


def _init(archive: str) -> None:
    global _zip
    _zip = zipfile.ZipFile(archive)


def _work(args: tuple[list[str], bool]) -> tuple[np.ndarray, np.ndarray]:
    names, cleanup = args
    imgs = np.zeros((len(names), CANON, CANON), np.uint8)
    ink = np.zeros(len(names), np.float32)
    for i, n in enumerate(names):
        try:
            raw = np.array(Image.open(io.BytesIO(_zip.read(n))))
            imgs[i] = canonicalise(raw, photo_cleanup=cleanup)
            ink[i] = (imgs[i] > 64).mean()
        except Exception as e:  # unreadable image: leave blank, QC will exclude it
            print(f"  failed {n}: {e!r}", flush=True)
            ink[i] = -1
    return imgs, ink


def make_splits(labels: np.ndarray, groups: np.ndarray, qc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    split = np.full(len(labels), -1, np.int8)
    ok = np.flatnonzero(qc)
    if groups[0] != "":
        uniq = np.unique(groups[ok])
        rng.shuffle(uniq)
        n_tr, n_va = int(FRACS[0] * len(uniq)), int(FRACS[1] * len(uniq))
        which = {g: 0 for g in uniq[:n_tr]} | {g: 1 for g in uniq[n_tr:n_tr + n_va]} | \
                {g: 2 for g in uniq[n_tr + n_va:]}
        split[ok] = [which[g] for g in groups[ok]]
    else:  # stratified random
        for c in np.unique(labels[ok]):
            idx = ok[labels[ok] == c]
            rng.shuffle(idx)
            n_tr, n_va = int(FRACS[0] * len(idx)), int(FRACS[1] * len(idx))
            split[idx[:n_tr]], split[idx[n_tr:n_tr + n_va]], split[idx[n_tr + n_va:]] = 0, 1, 2
    return split


def keep_splits(old_npz: Path, names: list[str], labels: np.ndarray, qc: np.ndarray) -> np.ndarray:
    """Reuse an earlier build's split for every image that still passes QC (so before/after comparisons use
    the same test images). Images failing QC now -> -1; images that newly pass QC are assigned by a seeded
    per-class draw with the usual fractions."""
    old = np.load(old_npz)
    assert list(old["files"]) == list(names), "file lists differ: cannot keep splits"
    split = np.where(qc, old["split"], -1).astype(np.int8)
    new = np.flatnonzero(qc & (old["split"] == -1))
    rng = np.random.default_rng(SEED + 1)
    groups = old["groups"]
    for i in new:
        if groups[i] != "":   # writer-disjoint datasets: join the writer's existing split
            same = split[(groups == groups[i]) & (split != -1)]
            if len(same):
                split[i] = same[0]
                continue
        split[i] = rng.choice(3, p=FRACS)   # no writer info (AIBangla), or a writer with no other images
    print(f"  kept splits from {old_npz.name}: {int((qc & (old['split'] != -1)).sum())} kept, "
          f"{int((~qc & (old['split'] != -1)).sum())} now fail QC (-> excluded), {len(new)} newly pass QC (assigned)",
          flush=True)
    return split


def build(name: str, workers: int, keep_from: Path | None = None) -> None:
    rel, label_of, group_fn, cleanup = DATASETS[name]
    archive = RAW / rel
    names, labels = [], []
    for n in zipfile.ZipFile(archive).namelist():
        if not n.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        lab = label_of(n.split("/")[-2])
        if lab is not None:
            names.append(n)
            labels.append(lab)
    order = np.argsort(names)  # deterministic order
    names = [names[i] for i in order]
    labels = np.array(labels, np.int16)[order]
    stems = [n.split("/")[-1].rsplit(".", 1)[0] for n in names]
    groups = np.array([group_fn(s) if group_fn else "" for s in stems])

    print(f"[{name}] {len(names)} images, {len(np.unique(labels))} classes, "
          f"{len(np.unique(groups)) if group_fn else 'no'} writer groups; processing with {workers} workers",
          flush=True)
    t0 = time.time()
    chunk = 2000
    jobs = [(names[i:i + chunk], cleanup) for i in range(0, len(names), chunk)]
    imgs, ink = [], []
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(archive),)) as ex:
        for k, (a, b) in enumerate(ex.map(_work, jobs)):
            imgs.append(a)
            ink.append(b)
            if (k + 1) % 10 == 0 or k + 1 == len(jobs):
                print(f"[{name}]   {min((k + 1) * chunk, len(names))}/{len(names)}  "
                      f"({time.time() - t0:.0f}s)", flush=True)
    imgs, ink = np.concatenate(imgs), np.concatenate(ink)
    qc = (ink >= QC_MIN) & (ink <= QC_MAX)
    split = (keep_splits(keep_from, names, labels, qc) if keep_from
             else make_splits(labels, groups, qc, np.random.default_rng(SEED)))

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", images=imgs, labels=labels, groups=groups,
                        files=np.array(names), ink=ink, qc=qc, split=split)
    SPLITS.mkdir(parents=True, exist_ok=True)
    with gzip.open(SPLITS / f"{name}_splits.csv.gz", "wt", encoding="utf-8") as f:
        f.write("file,label,group,split\n")
        for n, lab, g, s in zip(names, labels, groups, split):
            f.write(f"{n},{lab},{g},{s}\n")

    excl = int((~qc).sum())
    print(f"[{name}] done in {time.time() - t0:.0f}s | QC excluded {excl} ({100 * excl / len(qc):.2f}%: "
          f"{int((ink < QC_MIN).sum())} near-empty, {int((ink > QC_MAX).sum())} blobs)", flush=True)
    for s, tag in enumerate(("train", "val", "test")):
        m = split == s
        cnt = np.bincount(labels[m], minlength=50)
        ng = len(np.unique(groups[m])) if group_fn else "-"
        print(f"[{name}]   {tag:5s} {int(m.sum()):6d} images | writers {ng} | per class {cnt.min()}-{cnt.max()}",
              flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--keep-splits-from", type=Path, default=None,
                    help="earlier .npz of the same dataset whose split assignment to reuse")
    a = ap.parse_args()
    for d in a.datasets:
        build(d, a.workers, a.keep_splits_from)
