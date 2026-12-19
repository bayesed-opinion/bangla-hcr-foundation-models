"""Extract frozen-backbone features for the processed datasets.

  python scripts/extract_features.py --subset full  --models dinov2_s14 clip_b16 ...
  python scripts/extract_features.py --subset pilot --invert 0 1
  python scripts/extract_features.py --subset full --amp      # fp16 autocast (T4; NOT GTX 16xx)

Output: features/<tag>/<model>/<dataset>.npz with
  idx           row indices into data/processed/<dataset>.npz
  <pool>        float16 (len(idx), D) for each pooled feature the backbone returns
tag = "<subset>_inv<0|1>". The pilot showed no polarity effect, so the default is 0
(images as stored: white ink on black). Existing outputs are skipped, so a stopped run resumes.
Subset "pilot": BanglaLekha only, 60/class from train + 40/class from val (seed fixed).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.backbones import SPECS, Backbone  # noqa: E402
from src.paths import DATA, DATASETS, FEATURES  # noqa: E402


def pilot_indices(labels: np.ndarray, split: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for s, k in [(0, 60), (1, 40)]:
        for c in range(50):
            pool = np.flatnonzero((split == s) & (labels == c))
            out.append(rng.choice(pool, size=k, replace=False))
    return np.sort(np.concatenate(out))


def check_amp(model, batch: np.ndarray, dev: str, inv: int) -> None:
    """fp16 features must match fp32 ones (cosine > 0.995), else stop."""
    x = torch.from_numpy(batch).to(dev)
    ref = model(x, invert=bool(inv))
    with torch.autocast("cuda", dtype=torch.float16):
        half = model(x, invert=bool(inv))
    for k in ref:
        cos = torch.nn.functional.cosine_similarity(ref[k].float(), half[k].float(), dim=1)
        print(f"  amp check {model.spec.key}/{k}: min cos {cos.min().item():.5f}", flush=True)
        assert torch.isfinite(half[k]).all() and cos.min() > 0.995, "fp16 features diverge from fp32"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(SPECS))
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--subset", choices=["pilot", "full"], default="full")
    ap.add_argument("--invert", nargs="+", type=int, default=[0])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast; checked against fp32 on batch 1")
    args = ap.parse_args()
    if args.subset == "pilot":
        args.datasets = ["banglalekha"]
    torch.backends.cudnn.benchmark = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for mk in args.models:
        model = None
        for inv in args.invert:
            for ds in args.datasets:
                out = FEATURES / f"{args.subset}_inv{inv}" / mk / f"{ds}.npz"
                if out.exists():
                    print(f"skip {out}", flush=True)
                    continue
                d = np.load(DATA / f"{ds}.npz")
                imgs = d["images"]
                idx = (pilot_indices(d["labels"], d["split"]) if args.subset == "pilot"
                       else np.arange(len(imgs)))
                if model is None:
                    model = Backbone(SPECS[mk]).to(dev)   # fp32 default: fp16 gives NaNs on GTX 16xx
                    if args.amp:
                        check_amp(model, imgs[idx[:args.batch]], dev, inv)
                feats: dict[str, list[np.ndarray]] = {}
                t = time.time()
                for i in range(0, len(idx), args.batch):
                    x = torch.from_numpy(imgs[idx[i:i + args.batch]]).to(dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                        out_b = model(x, invert=bool(inv))
                    for k, v in out_b.items():
                        feats.setdefault(k, []).append(v.float().cpu().numpy().astype(np.float16))
                    if (i // args.batch) % 200 == 0 and i:
                        r = i / (time.time() - t)
                        print(f"  {mk} {ds} inv{inv}: {i}/{len(idx)}  {r:.0f} img/s  "
                              f"eta {(len(idx) - i) / r / 60:.0f} min", flush=True)
                arrs = {k: np.concatenate(v) for k, v in feats.items()}
                for k, a in arrs.items():
                    assert np.isfinite(a).all(), f"non-finite features {mk}/{ds}/{k}"
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(out.stem + ".tmp.npz")
                np.savez(tmp, idx=idx, **arrs)
                tmp.replace(out)
                dt = time.time() - t
                print(f"done {mk} {ds} inv{inv}: {len(idx)} imgs in {dt / 60:.1f} min "
                      f"({len(idx) / dt:.0f} img/s) -> {out}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
