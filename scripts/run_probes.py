"""Linear-probe experiments on frozen features (RQ1-RQ4).

For every backbone and every training dataset:
  full    probe on the whole train split (weight decay chosen on that dataset's val)
  budget  probe on k labelled images per class, k in BUDGETS, SEEDS random draws;
          the draw depends only on (dataset, k, seed), so all backbones see the same images
Every probe is scored on the test split of all three datasets (in-domain + cross-dataset).

Output (RUNS/):
  probes.csv                  one row per (probe, eval dataset), appended as it goes
  preds/<model>__<train>.npz  test predictions of the full probes on every eval dataset
Restartable: rows already in probes.csv are skipped.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.backbones import SPECS  # noqa: E402
from src.paths import DATA, DATASETS, FEATURES, RUNS  # noqa: E402
from src.probe import fit_probe, metrics, pooled  # noqa: E402

BUDGETS = [1, 2, 5, 10, 20, 50, 100, 200, 500]
SEEDS = [0, 1, 2, 3, 4]
FIELDS = ["model", "pool", "train_ds", "k", "seed", "n_train", "wd", "val_acc",
          "eval_ds", "acc", "macro_f1", "secs"]


def budget_indices(labels: np.ndarray, train_rows: np.ndarray, k: int, seed: int, ds_i: int) -> np.ndarray:
    rng = np.random.default_rng([ds_i, k, seed])
    return np.concatenate([rng.choice(train_rows[labels[train_rows] == c], size=k, replace=False)
                           for c in range(50)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full_inv0")
    ap.add_argument("--models", nargs="+", default=list(SPECS))
    ap.add_argument("--skip-budgets", action="store_true")
    ap.add_argument("--budgets", nargs="+", type=int, default=BUDGETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()

    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "preds").mkdir(exist_ok=True)
    out = RUNS / "probes.csv"
    done = set()
    if out.exists():
        with open(out, newline="") as fh:
            done = {(r["model"], r["train_ds"], r["k"], r["seed"]) for r in csv.DictReader(fh)}
    new_file = not out.exists()
    fh = open(out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        w.writeheader()

    data = {ds: dict(np.load(DATA / f"{ds}.npz")) for ds in DATASETS}
    rows_of = {ds: {s: np.flatnonzero(data[ds]["split"] == s) for s in (0, 1, 2)} for ds in DATASETS}

    for mk in args.models:
        feats = {}
        for ds in DATASETS:
            f = dict(np.load(FEATURES / args.tag / mk / f"{ds}.npz"))
            assert np.array_equal(f["idx"], np.arange(len(data[ds]["labels"]))), "features not aligned"
            pool = "gap" if "gap" in f else "cat"
            feats[ds] = pooled(f, pool)
        print(f"== {mk} pool={pool} dim={feats[DATASETS[0]].shape[1]}", flush=True)

        jobs = [("full", 0)] + ([] if args.skip_budgets else [(k, s) for k in args.budgets for s in args.seeds])
        for ti, tds in enumerate(DATASETS):
            y = data[tds]["labels"]
            tr, va = rows_of[tds][0], rows_of[tds][1]
            for k, seed in jobs:
                if (mk, tds, str(k), str(seed)) in done:
                    continue
                t = time.time()
                sel = tr if k == "full" else budget_indices(y, tr, k, seed, ti)
                r = fit_probe(feats[tds][sel], y[sel], feats[tds][va], y[va])
                preds = {}
                for eds in DATASETS:
                    te = rows_of[eds][2]
                    p = r.predict(feats[eds][te])
                    m = metrics(data[eds]["labels"][te], p)
                    preds[eds] = p.astype(np.int8)
                    w.writerow({"model": mk, "pool": pool, "train_ds": tds, "k": k, "seed": seed,
                                "n_train": len(sel), "wd": r.wd, "val_acc": round(r.val_acc, 5),
                                "eval_ds": eds, "acc": round(m["acc"], 5),
                                "macro_f1": round(m["macro_f1"], 5), "secs": round(time.time() - t, 1)})
                fh.flush()
                if k == "full":
                    np.savez(RUNS / "preds" / f"{mk}__{tds}.npz", sweep=np.array(list(r.sweep.items())),
                             **{f"pred_{e}": preds[e] for e in DATASETS})
                    print(f"  full {tds}: val {r.val_acc:.4f}  test "
                          + " ".join(f"{e}={np.mean(preds[e] == data[e]['labels'][rows_of[e][2]]):.4f}"
                                     for e in DATASETS) + f"  wd={r.wd:g}  {time.time() - t:.0f}s", flush=True)
            torch.cuda.empty_cache()
        print(f"   {mk} finished", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
