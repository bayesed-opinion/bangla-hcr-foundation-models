"""Build Kaggle jobs from this repository (driven through the Kaggle CLI).

  python scripts/kaggle_job.py dataset          # stage processed arrays as a PRIVATE dataset folder
  python scripts/kaggle_job.py build extract    # kaggle/build/extract/{run.py,kernel-metadata.json}
  python scripts/kaggle_job.py build probes

Then:  kaggle datasets create -p kaggle/staging/dataset        (first time; private by default)
       kaggle kernels push -p kaggle/build/<job> --accelerator NvidiaTeslaT4
       kaggle kernels status <user>/bhcr-<job>
       kaggle kernels output <user>/bhcr-<job> -p kaggle/output/<job>

run.py embeds the project's own source files verbatim (base64), writes them to
/kaggle/working/code, records library versions and runs the job, so each Kaggle
version's output carries the exact code that produced it.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "kaggle"
CODE_FILES = ["src/__init__.py", "src/paths.py", "src/backbones.py", "src/probe.py", "src/cnn.py",
              "src/finetune.py", "scripts/extract_features.py", "scripts/run_probes.py",
              "scripts/run_finetune.py"]
DATASET_SLUG = "bhcr-processed"

# fine-tuning pilot: one model pair per GPU
FT_GROUPS = [["vitb16_in21k", "dinov2_b14"], ["mae_b16", "siglip_b16"]]
# two T4s: split the backbones into two roughly equal-cost groups, one process per GPU
EXTRACT_GROUPS = [["dinov2_b14", "vitb16_in21k", "dinov2_s14", "resnet50_in1k"],
                  ["clip_b16", "siglip_b16", "mae_b16"]]

PRELUDE = r'''
import base64, glob, os, subprocess, sys, time
from pathlib import Path
W = Path("/kaggle/working"); CODE = W / "code"; LOGS = W / "logs"
for rel, b64 in FILES.items():
    p = CODE / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode(b64))
LOGS.mkdir(exist_ok=True)
# only the processed dataset: attached kernel outputs also contain <dataset>.npz feature files
hits = [h for h in glob.glob("/kaggle/input/**/banglalekha.npz", recursive=True)
        if Path(h).parent.name == DATASET_SLUG]
assert len(hits) == 1, f"processed dataset not found uniquely: {hits}"
ENV = dict(os.environ, BHCR_DATA=str(Path(hits[0]).parent), HF_HOME="/tmp/hf",
           PYTHONUNBUFFERED="1", TRANSFORMERS_VERBOSITY="error", HF_HUB_DISABLE_PROGRESS_BARS="1",
           USE_HUB_KERNELS="NO")
print("data:", ENV["BHCR_DATA"], flush=True)
subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, "-c", "import torch, transformers, timm, numpy, sklearn; "
                "print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count()); "
                "print('transformers', transformers.__version__, 'timm', timm.__version__, "
                "'numpy', numpy.__version__, 'sklearn', sklearn.__version__)"], env=ENV, check=True)

def run_parallel(cmds):
    """cmds: list of (name, argv, extra_env). Runs concurrently; fails if any fails."""
    procs = []
    for name, argv, extra in cmds:
        fh = open(LOGS / f"{name}.log", "w")
        procs.append((name, subprocess.Popen([sys.executable] + argv, cwd=CODE, env=dict(ENV, **extra),
                                             stdout=fh, stderr=subprocess.STDOUT), fh))
    t = time.time()
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(60)
        for name, _, _ in procs:
            lines = (LOGS / f"{name}.log").read_text(errors="replace").strip().splitlines()
            print(f"[{(time.time() - t) / 60:5.1f} min] {name}: {lines[-1] if lines else ''}", flush=True)
    bad = []
    for name, p, fh in procs:
        fh.close()
        print(f"===== {name} (exit {p.returncode}) =====")
        print((LOGS / f"{name}.log").read_text(errors="replace")[-6000:], flush=True)
        if p.returncode:
            bad.append(name)
    if bad:
        raise SystemExit(f"failed: {bad}")
'''

JOBS = {
    "extract": r'''
run_parallel([(f"extract_gpu{g}", ["scripts/extract_features.py", "--subset", "full", "--amp",
               "--batch", "256", "--models", *models], {"CUDA_VISIBLE_DEVICES": str(g),
               "BHCR_FEATURES": str(W / "features")}) for g, models in enumerate(GROUPS)])
print("DONE extract", flush=True)
''',
    "ftpilot": r'''
run_parallel([(f"ftpilot_gpu{g}", ["scripts/run_finetune.py", "--mode", "pilot", "--models", *models,
               *(["--pilot-grid", PILOT_GRID] if PILOT_GRID else [])],
               {"CUDA_VISIBLE_DEVICES": str(g), "BHCR_RUNS": str(W / "runs" / f"gpu{g}")})
              for g, models in enumerate(FT_GROUPS)])
print("DONE ftpilot", flush=True)
''',
    "ft": r'''
(CODE / "lrs.json").write_text(LRS_JSON)
run_parallel([(f"ft_{method}", ["scripts/run_finetune.py", "--mode", "main", "--models", FT_MODEL,
               "--methods", method, "--lr-json", "lrs.json", "--jobs", FT_JOBS],
               {"CUDA_VISIBLE_DEVICES": str(g), "BHCR_RUNS": str(W / "runs" / method)})
              for g, method in enumerate(["ft", "lora"])])
print("DONE ft", flush=True)
''',
    "probes": r'''
feat = glob.glob("/kaggle/input/**/full_inv0", recursive=True)
assert feat, "extract kernel output not attached"
print("features:", feat[0], flush=True)
run_parallel([("probes", ["scripts/run_probes.py"], {"BHCR_FEATURES": str(Path(feat[0]).parent),
               "BHCR_RUNS": str(W / "runs")})])
print("DONE probes", flush=True)
''',
}


def kaggle_user() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if cfg.exists():
        return json.loads(cfg.read_text())["username"]
    sys.exit("Kaggle username unknown: set KAGGLE_USERNAME or create ~/.kaggle/kaggle.json")


def stage_dataset(user: str) -> None:
    d = KAGGLE / "staging" / "dataset"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for ds in ["banglalekha", "ekush", "aibangla"]:
        shutil.copy2(ROOT / "data" / "processed" / f"{ds}.npz", d / f"{ds}.npz")
    meta = {
        "title": DATASET_SLUG, "id": f"{user}/{DATASET_SLUG}",
        "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
        "subtitle": "Canonical 28x28 Bangla basic characters (50 classes), three datasets",
        "description": ("Private working copy. Derived from BanglaLekha-Isolated v2 (CC BY 4.0), "
                        "Ekush (CC BY-NC-SA 4.0) and AIBangla (CC BY 4.0): 50 basic characters, "
                        "preprocessed to 28x28 white-on-black uint8 with writer-disjoint splits."),
    }
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    print("staged", d, sorted(p.name for p in d.iterdir()))


FT_JOBS = "10:0,1,2 50:0,1,2 500:0 full:0"


def build(job: str, user: str, model: str | None = None) -> None:
    """job 'ft' needs a model; its kernel is bhcr-ft-<model>, using runs/ft_lrs.json.
    job 'ftpilot' takes an optional JSON LR grid in place of the model argument."""
    pilot_grid = model if job == "ftpilot" else None
    model = None if job == "ftpilot" else model
    groups = FT_GROUPS
    if pilot_grid and "groups" in json.loads(pilot_grid):   # {"grid": {...}, "groups": [[...], ...]}
        cfg = json.loads(pilot_grid)
        groups, pilot_grid = cfg["groups"], json.dumps(cfg["grid"])
    slug = job if model is None else f"{job}-{model.replace('_', '-')}"
    d = KAGGLE / "build" / slug
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    files = {rel: base64.b64encode((ROOT / rel).read_bytes()).decode() for rel in CODE_FILES}
    src = ("# Generated by scripts/kaggle_job.py - do not edit; edit the repository and rebuild.\n"
           f"FILES = {json.dumps(files, indent=0)}\nGROUPS = {EXTRACT_GROUPS!r}\nFT_GROUPS = {groups!r}\n"
           f"DATASET_SLUG = {DATASET_SLUG!r}\nFT_MODEL = {model!r}\nFT_JOBS = {FT_JOBS!r}\n"
           f"PILOT_GRID = {pilot_grid!r}\n"
           f"LRS_JSON = {(ROOT / 'runs' / 'ft_lrs.json').read_text() if model else '{}'!r}\n"
           + PRELUDE + JOBS[job])
    compile(src, "run.py", "exec")
    (d / "run.py").write_text(src, encoding="utf-8")
    meta = {
        "id": f"{user}/bhcr-{slug}", "title": f"bhcr-{slug}", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET_SLUG}"],
        "kernel_sources": [f"{user}/bhcr-extract"] if job == "probes" else [],
        "competition_sources": [], "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("built", d)


if __name__ == "__main__":
    cmd = sys.argv[1]
    user = os.environ.get("KAGGLE_USER_OVERRIDE") or kaggle_user()
    if cmd == "dataset":
        stage_dataset(user)
    elif cmd == "build":
        build(sys.argv[2], user, sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        sys.exit(__doc__)
