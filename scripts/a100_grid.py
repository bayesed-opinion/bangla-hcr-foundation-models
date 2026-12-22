"""Run the full fine-tuning grid on ONE shared GPU (e.g. an A100 80 GB) under a hard memory budget.

Grid (nothing trimmed): every model+method in runs/ft_lrs.json (6 ViTs x {ft, lora} + ResNet-50 ft)
x 3 training datasets x budgets {1,2,5,10,20,50,100,200,500} and the full train split x seeds {0,1,2}.
Budget runs are tested in-domain; full-data runs on all three test sets (cross-dataset).

One task = one (model+method, training dataset) = one run_finetune.py process doing its 30 runs.
Tasks are packed onto the GPU so that the SUM of the per-process memory caps stays within --budget-gb
(default 17.5 GB, under the 15-20 GB share). Each process gets a hard cap via BHCR_GPU_MEM_GB
(torch.cuda.set_per_process_memory_fraction) = 1.15 x its pilot peak + 1 GB. A task only starts if
nvidia-smi also shows enough free memory, so other users of the GPU are never squeezed.
Processes run under `nice -n 19`.

Restartable: each task writes to runs/a100/<model+method>__<ds>/ and skips finished runs on restart.
Yield the GPU: `touch runs/a100/STOP` -> no new tasks start (running ones finish their current task;
kill them to free memory at once - rerunning later resumes from the last finished run).

  python scripts/a100_grid.py --smoke        # 2 tiny runs: checks install, speed, the memory cap
  python scripts/a100_grid.py --dry-run      # show tasks, caps and order
  python scripts/a100_grid.py                # run the grid (use inside tmux)
  python scripts/a100_grid.py --merge        # -> runs/finetune.csv + runs/preds/, checks completeness
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "a100"
JOBS = " ".join(f"{k}:0,1,2" for k in [1, 2, 5, 10, 20, 50, 100, 200, 500, "full"])
DATASETS = ["banglalekha", "ekush", "aibangla"]
ROWS_PER_TASK = 9 * 3 + 3 * 3   # 9 budgets x 3 seeds (in-domain) + full x 3 seeds x 3 test sets


def pilot_stats() -> dict:
    """model+method -> (peak_gb, img_s) from the LR pilots."""
    st = {}
    with open(RUNS / "ft_pilot.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            p, s = st.get(r["model"], (0.0, []))
            st[r["model"]] = (max(p, float(r["peak_gb"])), s + [float(r["img_s"])])
    return {k: (p, sum(s) / len(s)) for k, (p, s) in st.items()}


def gpu_free_gb(gpu: str) -> float:
    q = subprocess.run(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True)
    return float(q.stdout.strip().splitlines()[0]) / 1024


def task_cmd(name: str, ds: str, jobs: str, extra: list[str]) -> list[str]:
    mk, method = name.split("+")
    cmd = [sys.executable, str(ROOT / "scripts" / "run_finetune.py"), "--mode", "main", "--models", mk,
           "--methods", method, "--datasets", ds, "--jobs", jobs, "--lr-json", str(RUNS / "ft_lrs.json"), *extra]
    return (["nice", "-n", "19"] if shutil.which("nice") else []) + cmd


def task_env(runs_dir: Path, cap: float, gpu: str) -> dict:
    env = dict(os.environ)
    env.update(BHCR_RUNS=str(runs_dir), BHCR_GPU_MEM_GB=f"{cap:.1f}", CUDA_VISIBLE_DEVICES=gpu,
               CUDA_DEVICE_ORDER="PCI_BUS_ID",   # same GPU numbering as nvidia-smi
               USE_HUB_KERNELS="NO", PYTHONUNBUFFERED="1")
    return env


def run_grid(args) -> None:
    lrs = json.loads((RUNS / "ft_lrs.json").read_text())
    stats = pilot_stats()
    tasks = []
    for name in lrs:
        if args.only and name not in args.only:
            continue
        peak, ips = stats[name]
        for ds in DATASETS:
            tasks.append({"name": name, "ds": ds, "cap": round(1.15 * peak + 1.0, 1), "cost": 1.0 / ips})
    tasks.sort(key=lambda t: -t["cost"])          # longest first: better packing at the end
    for t in tasks:
        if t["cap"] > args.budget_gb:
            sys.exit(f"{t['name']} needs a {t['cap']} GB cap > budget {args.budget_gb} GB")
    if args.dry_run:
        for t in tasks:
            print(f"{t['name']:<20} {t['ds']:<12} cap {t['cap']:>5.1f} GB  rel. cost {t['cost'] * 100:.2f}")
        print(f"{len(tasks)} tasks, budget {args.budget_gb} GB, max {args.max_procs} processes, jobs: {JOBS}")
        return

    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    pending, running, failed, done = list(tasks), [], [], []
    t0 = time.time()
    solo = False
    while pending or running:
        for r in running[:]:
            rc = r["proc"].poll()
            if rc is None:
                continue
            running.remove(r)
            r["log"].close()
            (done if rc == 0 else failed).append(r["task"])
            print(f"[{(time.time() - t0) / 3600:5.2f} h] {'done' if rc == 0 else f'FAILED rc={rc}'}: "
                  f"{r['task']['name']} {r['task']['ds']}  ({len(done)}/{len(tasks)} done)", flush=True)
        if not pending and not running and failed and not solo:
            # one retry of failed tasks, one at a time with the whole budget (e.g. after an OOM)
            print(f"retrying {len(failed)} failed task(s) one at a time", flush=True)
            pending, failed, solo = [dict(t, cap=args.budget_gb) for t in failed], [], True
        stop = (OUT / "STOP").exists()
        used = sum(r["task"]["cap"] for r in running)
        for t in pending[:]:
            if stop or len(running) >= (1 if solo else args.max_procs):
                break
            if used + t["cap"] > args.budget_gb:
                continue
            try:
                free = gpu_free_gb(args.gpu)
            except Exception as e:  # noqa: BLE001
                print(f"nvidia-smi failed ({e}); not starting new tasks this round", flush=True)
                break
            if free < t["cap"] + 1.0:
                break                      # other users need the memory: wait
            runs_dir = OUT / f"{t['name']}__{t['ds']}"
            log = open(OUT / "logs" / f"{t['name']}__{t['ds']}.log", "a")
            proc = subprocess.Popen(task_cmd(t["name"], t["ds"], JOBS, []), cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, env=task_env(runs_dir, t["cap"], args.gpu))
            running.append({"task": t, "proc": proc, "log": log})
            pending.remove(t)
            used += t["cap"]
            print(f"[{(time.time() - t0) / 3600:5.2f} h] start {t['name']} {t['ds']} cap {t['cap']} GB "
                  f"(in use {used:.1f}/{args.budget_gb} GB, GPU free {free:.0f} GB)", flush=True)
        if stop and not running:
            print("STOP file present and nothing running: exiting (rerun to resume)", flush=True)
            break
        (OUT / "status.json").write_text(json.dumps(
            {"hours": round((time.time() - t0) / 3600, 2), "done": len(done), "total": len(tasks),
             "running": [f"{r['task']['name']} {r['task']['ds']}" for r in running],
             "failed": [f"{t['name']} {t['ds']}" for t in failed], "stop": stop}, indent=1))
        time.sleep(30)
    print(f"finished: {len(done)} done, {len(failed)} failed: {[(t['name'], t['ds']) for t in failed]}")
    sys.exit(1 if failed else 0)


def smoke(args) -> None:
    """Tiny runs: smallest (ViT-B LoRA) and largest-memory (DINOv2-B FT) pair, 50 steps, 500 test images."""
    out = RUNS / "a100_smoke"
    shutil.rmtree(out, ignore_errors=True)
    stats = pilot_stats()
    for name in ["vitb16_in21k+lora", "dinov2_b14+ft"]:
        cap = round(1.15 * stats[name][0] + 1.0, 1)
        cmd = task_cmd(name, "banglalekha", "1:0 full:0", ["--min-steps", "50", "--max-steps", "50",
                                                           "--test-limit", "500"])
        print(f"--- smoke {name} cap {cap} GB", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=task_env(out, cap, args.gpu), check=True)
    print(f"smoke OK -> {out / 'finetune.csv'} (check img_s and peak_gb; delete the folder afterwards)")


def merge(_args) -> None:
    lrs = json.loads((RUNS / "ft_lrs.json").read_text())
    rows, header, missing = [], None, []
    (RUNS / "preds").mkdir(exist_ok=True)
    for name in lrs:
        for ds in DATASETS:
            d = OUT / f"{name}__{ds}"
            f = d / "finetune.csv"
            got = []
            if f.exists():
                with open(f, newline="") as fh:
                    rd = csv.DictReader(fh)
                    header = header or rd.fieldnames
                    got = list(rd)
            if len(got) != ROWS_PER_TASK:
                missing.append(f"{name} {ds}: {len(got)}/{ROWS_PER_TASK} rows")
            rows += got
            for p in (d / "preds").glob("*.npz") if (d / "preds").exists() else []:
                shutil.copy2(p, RUNS / "preds" / p.name)
    if header:
        with open(RUNS / "finetune.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            w.writerows(rows)
    print(f"merged {len(rows)} rows -> runs/finetune.csv")
    # too-high LRs collapse to chance with a finite loss (LR pilots), which the 'diverged' flag misses
    bad = sorted({(r["model"], r["train_ds"], r["k"], r["seed"], r["val_acc"]) for r in rows
                  if r["diverged"] == "True" or float(r["val_acc"]) < 0.10})
    print(f"{len(bad)} diverged/collapsed runs (val acc < 10%)" + "".join(f"\n  {b}" for b in bad))
    print("INCOMPLETE:\n  " + "\n  ".join(missing) if missing else "complete: every task has all its rows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget-gb", type=float, default=17.5, help="sum of per-process caps (CUDA contexts add ~0.5 GB each)")
    ap.add_argument("--max-procs", type=int, default=3)
    ap.add_argument("--gpu", default=os.environ.get("BHCR_GPU", "0"), help="GPU index as nvidia-smi shows it")
    ap.add_argument("--only", nargs="*", help="restrict to these model+method names")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    (smoke if args.smoke else merge if args.merge else run_grid)(args)


if __name__ == "__main__":
    main()
