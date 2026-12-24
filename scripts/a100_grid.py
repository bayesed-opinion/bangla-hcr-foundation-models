"""Run the full fine-tuning grid on ONE shared GPU (e.g. an A100 80 GB) under a hard memory budget.

Grid (nothing trimmed): every model+method in runs/ft_lrs.json (6 ViTs x {ft, lora} + ResNet-50 ft)
x 3 training datasets x budgets {1,2,5,10,20,50,100,200,500} and the full train split x seeds {0,1,2}.
Budget runs are tested in-domain; full-data runs on all three test sets (cross-dataset).

One task = one (model+method, training dataset) = one run_finetune.py process doing its 30 runs.
The project's GPU budget is the number in runs/a100/BUDGET_GB (re-read every 30 s; --budget-gb if the
file is missing). It is for THIS PROJECT ONLY: the user's whole container must stay <= 20 GB, and
nvidia-smi inside the container can't see per-process memory, so the user sets the budget to whatever
their other work leaves free. Each process gets a hard cap via BHCR_GPU_MEM_GB
(torch.cuda.set_per_process_memory_fraction) = 1.15 x its pilot peak + 1 GB, and counts against the
budget as cap + CTX_GB (CUDA context and libraries, measured ~0.5 GB here). Lowering the budget
below what is running stops the newest tasks at once; they resume later from their last finished run.
A task only starts if nvidia-smi also shows enough free memory, so other users are never squeezed.
Processes run at normal priority with 1 CPU thread each (nice 19 + 8 threads starved them on the busy node).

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
CTX_GB = 1.0                     # per-process memory outside the cap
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
    return cmd   # normal priority: at nice 19 on this busy node, loading/evaluation was starved of CPU (5 min vs 0.2 min)


def task_env(runs_dir: Path, cap: float, gpu: str, ckpt: bool = False) -> dict:
    env = dict(os.environ)
    env["BHCR_GRAD_CKPT"] = "1" if ckpt else "0"
    env.update(BHCR_RUNS=str(runs_dir), BHCR_GPU_MEM_GB=f"{cap:.1f}", CUDA_VISIBLE_DEVICES=gpu,
               CUDA_DEVICE_ORDER="PCI_BUS_ID",   # same GPU numbering as nvidia-smi
               USE_HUB_KERNELS="NO", PYTHONUNBUFFERED="1",
               # one CPU thread per process: on the busy shared node more threads only wait on each other
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def extras_done() -> set:
    try:
        return set((OUT / "extra_done.txt").read_text().split())
    except OSError:
        return set()


def new_extras(pending, running, failed) -> list:
    """Jobs listed in runs/a100/extra_tasks.json that are not done, queued, running or failed yet.
    Entry: {"name": str, "cmd": [script, args...] (run with this Python, from the project root),
            "cap": GB (hard per-process cap), "after": [names that must finish first], "env": {...}}"""
    try:
        entries = json.loads((OUT / "extra_tasks.json").read_text())
    except (OSError, ValueError):
        return []
    known = extras_done() | {t["name"] for t in pending + failed} | {r["orig"]["name"] for r in running}
    return [dict(e, ds="extra", cost=0.0, extra=True) for e in entries if e["name"] not in known]


def read_budget(default: float) -> float:
    try:
        return float((OUT / "BUDGET_GB").read_text().strip())
    except (OSError, ValueError):
        return default


def run_grid(args) -> None:
    lrs = json.loads((RUNS / "ft_lrs.json").read_text())
    stats = pilot_stats()
    f = RUNS / "a100_ckpt_peaks.json"
    ckpt_peaks = json.loads(f.read_text()) if f.exists() else {}
    tasks = []
    for name in lrs:
        if args.only and name not in args.only:
            continue
        peak, ips = stats[name]
        for ds in DATASETS:
            t = {"name": name, "ds": ds, "cap": round(1.15 * peak + 1.0, 1), "cost": 1.0 / ips}
            if name in ckpt_peaks:   # measured peak with gradient checkpointing (same maths, less memory)
                t["ckpt_cap"] = round(1.15 * ckpt_peaks[name] + 1.0, 1)
            tasks.append(t)
    tasks.sort(key=lambda t: (t["ds"] == "aibangla", -t["cost"]))   # AIBangla last; longest first
    if args.dry_run:
        for t in tasks:
            print(f"{t['name']:<20} {t['ds']:<12} cap {t['cap']:>5.1f} GB  footprint {t['cap'] + CTX_GB:>5.1f} GB"
                  f"  rel. cost {t['cost'] * 100:.2f}")
        print(f"{len(tasks)} tasks, budget {args.budget_gb} GB, max {args.max_procs} processes, jobs: {JOBS}")
        return

    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    def finished(t):   # all runs of this task already recorded (e.g. before a restart)
        f = OUT / f"{t['name']}__{t['ds']}" / "finetune.csv"
        try:
            return sum(1 for _ in open(f)) - 1 >= ROWS_PER_TASK
        except OSError:
            return False
    done = [t for t in tasks if finished(t)]
    pending, running, failed = [t for t in tasks if not finished(t)], [], []
    if done:
        print(f"{len(done)} tasks already complete; {len(pending)} to run", flush=True)
    t0 = time.time()
    solo = False
    while pending or running or new_extras(pending, running, failed):
        budget = read_budget(args.budget_gb)
        for e in new_extras(pending, running, failed):   # extra jobs go first, within the same budget
            pending.insert(0, e)
            print(f"[{(time.time() - t0) / 3600:5.2f} h] queued extra job {e['name']} (cap {e['cap']} GB)", flush=True)
        # budget lowered below what is running: stop the newest tasks now (they resume later)
        while running and sum(r["task"]["cap"] + CTX_GB for r in running) > budget:
            r = running.pop()
            r["proc"].terminate()
            try:
                r["proc"].wait(timeout=60)
            except subprocess.TimeoutExpired:
                r["proc"].kill()
                r["proc"].wait()
            r["log"].close()
            pending.insert(0, r["orig"])
            print(f"[{(time.time() - t0) / 3600:5.2f} h] budget {budget:g} GB: stopped {r['task']['name']} "
                  f"{r['task']['ds']} (requeued)", flush=True)
        for r in running[:]:
            rc = r["proc"].poll()
            if rc is None:
                continue
            running.remove(r)
            r["log"].close()
            (done if rc == 0 else failed).append(r["orig"])
            if rc == 0 and r["orig"].get("extra"):
                with open(OUT / "extra_done.txt", "a") as fh:
                    fh.write(r["orig"]["name"] + "\n")
            print(f"[{(time.time() - t0) / 3600:5.2f} h] {'done' if rc == 0 else f'FAILED rc={rc}'}: "
                  f"{r['task']['name']} {r['task']['ds']}  ({sum(not t.get('extra') for t in done)}/{len(tasks)} grid tasks done)", flush=True)
        if not pending and not running and failed and not solo:
            # one retry of failed tasks, one at a time with the whole budget (e.g. after an OOM)
            print(f"retrying {len(failed)} failed task(s) one at a time", flush=True)
            pending, failed, solo = [dict(t, cap=round(t["cap"] * 1.3, 1),
                                          **({"ckpt_cap": round(t["ckpt_cap"] * 1.3, 1)} if "ckpt_cap" in t else {}))
                                     for t in failed], [], True
        stop = (OUT / "STOP").exists()
        try:   # datasets listed in runs/a100/HOLD (one per line) are not started yet
            hold = set((OUT / "HOLD").read_text().split())
        except OSError:
            hold = set()
        used = sum(r["task"]["cap"] + CTX_GB for r in running)
        for orig in pending[:]:
            if stop or len(running) >= (1 if solo else args.max_procs):
                break
            if orig["ds"] in hold:
                continue
            if orig.get("extra") and not set(orig.get("after", [])) <= extras_done():
                continue
            if orig["cap"] + CTX_GB <= budget:
                t = dict(orig, ckpt=False)
            elif orig.get("ckpt_cap") and orig["ckpt_cap"] + CTX_GB <= budget:
                t = dict(orig, cap=orig["ckpt_cap"], ckpt=True)
            else:
                continue
            if used + t["cap"] + CTX_GB > budget:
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
            env = task_env(runs_dir, t["cap"], args.gpu, t["ckpt"])
            if t.get("extra"):
                env.update({k: str(v) for k, v in t.get("env", {}).items()})
                cmd = [sys.executable, *t["cmd"]]
            else:
                cmd = task_cmd(t["name"], t["ds"], JOBS, [])
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append({"task": t, "orig": orig, "proc": proc, "log": log})
            pending.remove(orig)
            used += t["cap"] + CTX_GB
            print(f"[{(time.time() - t0) / 3600:5.2f} h] start {t['name']} {t['ds']} cap {t['cap']} GB"
                  f"{' (grad. checkpointing)' if t['ckpt'] else ''} "
                  f"(project in use {used:.1f}/{budget:g} GB, GPU free {free:.0f} GB)", flush=True)
        need = [min(t["cap"], t.get("ckpt_cap", t["cap"])) + CTX_GB for t in pending]
        if pending and not running and not stop and all(t["ds"] in hold for t in pending):
            print(f"only held datasets left ({', '.join(sorted(hold))}): waiting for runs/a100/HOLD to change", flush=True)
            time.sleep(270)
        elif pending and not running and not stop and min(need) > budget:
            print(f"budget {budget:g} GB is below the smallest pending task ({min(need):.1f} GB): waiting", flush=True)
        if stop and not running:
            print("STOP file present and nothing running: exiting (rerun to resume)", flush=True)
            break
        (OUT / "status.json").write_text(json.dumps(
            {"hours": round((time.time() - t0) / 3600, 2), "done": len(done), "total": len(tasks),
             "budget_gb": budget, "in_use_gb": round(sum(r["task"]["cap"] + CTX_GB for r in running), 1),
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


def merge(args) -> None:
    dest = Path(args.out) if args.out else RUNS
    lrs = json.loads((RUNS / "ft_lrs.json").read_text())
    rows, header, missing = [], None, []
    (dest / "preds").mkdir(parents=True, exist_ok=True)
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
                shutil.copy2(p, dest / "preds" / p.name)
    if header:
        with open(dest / "finetune.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            w.writerows(rows)
    print(f"merged {len(rows)} rows -> {dest / 'finetune.csv'}")
    # too-high LRs collapse to chance with a finite loss (LR pilots), which the 'diverged' flag misses
    bad = sorted({(r["model"], r["train_ds"], r["k"], r["seed"], r["val_acc"]) for r in rows
                  if r["diverged"] == "True" or float(r["val_acc"]) < 0.10})
    print(f"{len(bad)} diverged/collapsed runs (val acc < 10%)" + "".join(f"\n  {b}" for b in bad))
    print("INCOMPLETE:\n  " + "\n  ".join(missing) if missing else "complete: every task has all its rows")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget-gb", type=float, default=0.0,
                    help="project GPU budget if runs/a100/BUDGET_GB is missing (0 = start nothing)")
    ap.add_argument("--max-procs", type=int, default=3)
    ap.add_argument("--gpu", default=os.environ.get("BHCR_GPU", "0"), help="GPU index as nvidia-smi shows it")
    ap.add_argument("--only", nargs="*", help="restrict to these model+method names")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--out", default=None, help="--merge: destination folder (default runs/)")
    args = ap.parse_args()
    (smoke if args.smoke else merge if args.merge else run_grid)(args)


if __name__ == "__main__":
    main()
