"""Fine-tuning experiments (full fine-tuning and LoRA) on Kaggle GPUs or a shared A100 (scripts/a100_grid.py).

  pilot: BanglaLekha, k=50 (seed-0 draw), fixed short schedule, learning-rate grid per method;
         -> RUNS/ft_pilot.csv (val accuracy, throughput, memory). Chooses the LR per model+method.
  main:  for each training dataset: budgets k (same draws as probes/CNN) and the full train split,
         with the LR from --lr-json; test in-domain, plus all three test sets for full data.
         -> RUNS/finetune.csv (columns as probes.csv + method, lr, steps, img_s, peak_gb),
            RUNS/preds/<model>+<method>__<train>__s<seed>.npz for full-data runs.
Checkpoint selection: best of 5 evaluations on a fixed validation subset (40/class).
Restartable: finished (model, method, train, k, seed) rows are skipped.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_probes import FIELDS, budget_indices  # noqa: E402
from src.backbones import SPECS  # noqa: E402
from src.finetune import FineTuner, predict, train  # noqa: E402
from src.paths import DATA, DATASETS, RUNS  # noqa: E402

PILOT_LRS = {"ft": [1e-5, 3e-5, 1e-4], "lora": [2e-4, 6e-4, 2e-3]}
EXTRA = ["method", "lr", "steps", "img_s", "peak_gb", "diverged", "grad_ckpt"]


def val_subset(labels, val_rows, ds_i, per_class=40):
    rng = np.random.default_rng([ds_i, 999])
    return np.concatenate([rng.choice(val_rows[labels[val_rows] == c], size=per_class, replace=False)
                           for c in range(50)])


def n_steps(n_train: int, batch: int, min_steps: int, epochs: int, max_steps: int) -> int:
    return int(max(min_steps, min(epochs * np.ceil(n_train / batch), max_steps)))


def parse_jobs(spec: str):
    """'10:0,1,2 50:0 full:0' -> [(10,0),(10,1),(10,2),(50,0),('full',0)]"""
    out = []
    for tok in spec.split():
        k, seeds = tok.split(":")
        out += [(k if k == "full" else int(k), int(s)) for s in seeds.split(",")]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "main"], required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["ft", "lora"])
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--jobs", default="10:0 50:0 500:0 full:0")
    ap.add_argument("--lr-json", default=None, help='{"mae_b16+ft": 3e-5, ...}')
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--min-steps", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=2500)
    ap.add_argument("--pilot-steps", type=int, default=400)
    ap.add_argument("--pilot-grid", default=None, help='override, e.g. {"ft": [3e-4], "lora": [6e-3]}')
    ap.add_argument("--val-per-class", type=int, default=40)
    ap.add_argument("--grad-ckpt", action="store_true", default=os.environ.get("BHCR_GRAD_CKPT") == "1",
                    help="gradient checkpointing (same results, less memory, slower)")
    ap.add_argument("--test-limit", type=int, default=0, help="debug: score only the first N test images")
    args = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    cap_gb = float(os.environ.get("BHCR_GPU_MEM_GB", "0"))   # hard per-process cap on a shared GPU
    if cap_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb * 1e9 / total))
        print(f"GPU memory capped at {cap_gb:g} GB of {total / 1e9:.0f} GB", flush=True)

    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "preds").mkdir(exist_ok=True)
    out = RUNS / ("ft_pilot.csv" if args.mode == "pilot" else "finetune.csv")
    done = set()
    if out.exists():
        with open(out, newline="") as fh:
            done = {(r["model"], r["train_ds"], r["k"], r["seed"], r["lr"]) for r in csv.DictReader(fh)}
    new = not out.exists()
    fh = open(out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS + EXTRA)
    if new:
        w.writeheader()

    t_start = time.time()
    data = {ds: dict(np.load(DATA / f"{ds}.npz")) for ds in DATASETS}
    X = {ds: torch.from_numpy(data[ds]["images"]).to(dev) for ds in DATASETS}
    Y = {ds: torch.from_numpy(data[ds]["labels"].astype(np.int64)).to(dev) for ds in DATASETS}
    rows = {ds: {s: np.flatnonzero(data[ds]["split"] == s) for s in (0, 1, 2)} for ds in DATASETS}
    lrs = json.loads(Path(args.lr_json).read_text()) if args.lr_json else {}
    print(f"startup: data on GPU after {time.time() - t_start:.0f} s", flush=True)

    for mk in args.models:
        for method in args.methods:
            name = f"{mk}+{method}"
            if method == "lora" and mk.startswith("resnet"):
                continue   # LoRA targets attention projections; the ResNet baseline is full fine-tuning only
            if args.mode == "pilot":
                grid = json.loads(args.pilot_grid) if args.pilot_grid else PILOT_LRS
                plan = [("banglalekha", 50, 0, lr) for lr in grid[method]]
            else:
                plan = [(ds, k, s, lrs[name]) for ds in args.datasets for k, s in parse_jobs(args.jobs)]
            for tds, k, seed, lr in plan:
                key = (name, tds, str(k), str(seed), str(lr))
                if key in done:
                    continue
                ti = DATASETS.index(tds)
                y = data[tds]["labels"]
                tr = rows[tds][0] if k == "full" else budget_indices(y, rows[tds][0], k, seed, ti)
                va = val_subset(y, rows[tds][1], ti, args.val_per_class)
                steps = (args.pilot_steps if args.mode == "pilot"
                         else n_steps(len(tr), args.batch, args.min_steps, args.epochs, args.max_steps))
                t = time.time()
                torch.cuda.reset_peak_memory_stats()
                model = FineTuner(SPECS[mk], method, grad_ckpt=args.grad_ckpt).to(dev)
                t_model = time.time() - t
                print(f"== {name} {tds} k={k} seed={seed} lr={lr:g} n={len(tr)} steps={steps}", flush=True)
                trt, vat = torch.from_numpy(tr).to(dev), torch.from_numpy(va).to(dev)
                val_acc, ips, diverged = train(model, X[tds][trt], Y[tds][trt], X[tds][vat], Y[tds][vat],
                                     steps=steps, lr=lr, batch=args.batch, seed=1000 * ti + seed,
                                     log=lambda s: print(s, flush=True))
                peak = torch.cuda.max_memory_allocated() / 1e9
                t_train = time.time() - t - t_model
                evals = [] if args.mode == "pilot" else (DATASETS if k == "full" else [tds])
                preds = {}
                base = {"model": name, "pool": "cat", "train_ds": tds, "k": k, "seed": seed,
                        "n_train": len(tr), "wd": 0.05, "val_acc": round(val_acc, 5), "method": method,
                        "lr": lr, "steps": steps, "img_s": round(ips, 1), "peak_gb": round(peak, 2),
                        "diverged": diverged, "grad_ckpt": args.grad_ckpt}
                if not evals:
                    w.writerow({**base, "eval_ds": "", "acc": "", "macro_f1": "",
                                "secs": round(time.time() - t, 1)})
                for eds in evals:
                    te = rows[eds][2][:args.test_limit or None]
                    p = predict(model, X[eds][torch.from_numpy(te).to(dev)]).cpu().numpy()
                    yt = data[eds]["labels"][te]
                    preds[eds] = p.astype(np.int8)
                    w.writerow({**base, "eval_ds": eds, "acc": round(float((p == yt).mean()), 5),
                                "macro_f1": round(float(f1_score(yt, p, average="macro")), 5),
                                "secs": round(time.time() - t, 1)})
                fh.flush()
                if k == "full" and evals:
                    np.savez(RUNS / "preds" / f"{name}__{tds}__s{seed}.npz",
                             **{f"pred_{e}": preds[e] for e in evals})
                    # keep the weights (fp16) so test sets can be re-scored later without retraining
                    (RUNS / "ckpt").mkdir(exist_ok=True)
                    torch.save({k_: v.half() if v.is_floating_point() else v
                                for k_, v in model.trainable_state().items()},
                               RUNS / "ckpt" / f"{name}__{tds}__s{seed}.pt")
                msg = " ".join(f"{e}={np.mean(preds[e] == data[e]['labels'][rows[e][2][:args.test_limit or None]]):.4f}"
                               for e in evals)
                tot = time.time() - t
                print(f"   -> val {val_acc:.4f} {msg} | {ips:.0f} img/s, peak {peak:.1f} GB, {tot / 60:.1f} min "
                      f"(model load {t_model:.0f} s, train {t_train:.0f} s, test+save {tot - t_model - t_train:.0f} s)",
                      flush=True)
                del model
                torch.cuda.empty_cache()
    fh.close()


if __name__ == "__main__":
    main()
