"""Baseline: small CNN from scratch, same budgets/draws/splits as the linear probes.

For each training dataset and budget (full + k per class, same draws as run_probes.py):
train with AdamW + cosine schedule and augmentation; keep the checkpoint with the best
validation accuracy; score it on the test split of all three datasets.
Training length: max(MIN_STEPS, EPOCHS epochs). Full data uses seeds 0-2 (training
randomness); budgets use seeds 0-4 (draw + training randomness).

Output: RUNS/cnn.csv (same columns as probes.csv, model = "cnn_scratch"),
        RUNS/preds/cnn_scratch__<train>__s<seed>.npz for the full-data runs.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_probes import BUDGETS, FIELDS, SEEDS, budget_indices  # noqa: E402
from src.cnn import SmallCNN, augment, to_input  # noqa: E402
from src.paths import DATA, DATASETS, RUNS  # noqa: E402

EPOCHS, MIN_STEPS, BATCH, LR, WD, EVAL_EVERY = 30, 2000, 128, 2e-3, 5e-4, 250
MODEL = "cnn_scratch"


@torch.no_grad()
def predict(net, X: torch.Tensor, bs: int = 4096) -> np.ndarray:
    net.eval()
    out = [net(to_input(X[i:i + bs])).argmax(1) for i in range(0, len(X), bs)]
    net.train()
    return torch.cat(out).cpu().numpy()


def train_one(Xtr, ytr, Xva, yva, seed: int, dev: str):
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    net = SmallCNN().to(dev)
    steps = max(MIN_STEPS, EPOCHS * int(np.ceil(len(Xtr) / BATCH)))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    yva_np = yva.cpu().numpy()
    best, best_state, step = -1.0, None, 0
    n = len(Xtr)
    while step < steps:
        perm = torch.randperm(n, device=dev, generator=gen)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            if len(idx) < min(BATCH, n) // 2:
                continue
            x = augment(to_input(Xtr[idx]), gen)
            loss = F.cross_entropy(net(x), ytr[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % EVAL_EVERY == 0 or step == steps:
                acc = float((predict(net, Xva) == yva_np).mean())
                if acc > best:
                    best, best_state = acc, {k: v.detach().clone() for k, v in net.state_dict().items()}
            if step >= steps:
                break
    net.load_state_dict(best_state)
    return net, best, steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", nargs="+", type=int, default=BUDGETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--full-seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--skip-budgets", action="store_true")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "preds").mkdir(exist_ok=True)
    out = RUNS / "cnn.csv"
    done = set()
    if out.exists():
        with open(out, newline="") as fh:
            done = {(r["train_ds"], r["k"], r["seed"]) for r in csv.DictReader(fh)}
    new = not out.exists()
    fh = open(out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS + ["steps"])
    if new:
        w.writeheader()

    data = {ds: dict(np.load(DATA / f"{ds}.npz")) for ds in DATASETS}
    rows = {ds: {s: np.flatnonzero(data[ds]["split"] == s) for s in (0, 1, 2)} for ds in DATASETS}
    X = {ds: torch.from_numpy(data[ds]["images"]).to(dev) for ds in DATASETS}
    Y = {ds: torch.from_numpy(data[ds]["labels"].astype(np.int64)).to(dev) for ds in DATASETS}

    for tds in args.datasets:
        ti = DATASETS.index(tds)
        tr, va = rows[tds][0], rows[tds][1]
        jobs = [("full", s) for s in args.full_seeds]
        if not args.skip_budgets:
            jobs += [(k, s) for k in args.budgets for s in args.seeds]
        for k, seed in jobs:
            if (tds, str(k), str(seed)) in done:
                continue
            t = time.time()
            sel = tr if k == "full" else budget_indices(data[tds]["labels"], tr, k, seed, ti)
            sel_t = torch.from_numpy(sel).to(dev)
            va_t = torch.from_numpy(va).to(dev)
            net, val_acc, steps = train_one(X[tds][sel_t], Y[tds][sel_t], X[tds][va_t], Y[tds][va_t],
                                            seed=1000 * ti + seed, dev=dev)
            preds = {}
            for eds in DATASETS:
                te = torch.from_numpy(rows[eds][2]).to(dev)
                p = predict(net, X[eds][te])
                yt = data[eds]["labels"][rows[eds][2]]
                from sklearn.metrics import f1_score
                preds[eds] = p.astype(np.int8)
                w.writerow({"model": MODEL, "pool": "-", "train_ds": tds, "k": k, "seed": seed,
                            "n_train": len(sel), "wd": WD, "val_acc": round(val_acc, 5), "eval_ds": eds,
                            "acc": round(float((p == yt).mean()), 5),
                            "macro_f1": round(float(f1_score(yt, p, average="macro")), 5),
                            "secs": round(time.time() - t, 1), "steps": steps})
            fh.flush()
            if k == "full":
                np.savez(RUNS / "preds" / f"{MODEL}__{tds}__s{seed}.npz",
                         **{f"pred_{e}": preds[e] for e in DATASETS})
            print(f"{tds} k={k} seed={seed}: val {val_acc:.4f}  test "
                  + " ".join(f"{e}={np.mean(preds[e] == data[e]['labels'][rows[e][2]]):.4f}" for e in DATASETS)
                  + f"  {steps} steps  {time.time() - t:.0f}s", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
