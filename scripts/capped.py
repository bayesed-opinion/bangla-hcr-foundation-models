"""Run another script of this project under a hard GPU memory cap (for the scheduler's extra jobs).

  BHCR_GPU_MEM_GB=4 python scripts/capped.py scripts/run_cnn.py --datasets aibangla

The cap (torch.cuda.set_per_process_memory_fraction) is set before the script runs; the script then
runs exactly as it would on its own, with its own arguments.
"""
import os
import runpy
import sys
from pathlib import Path

import torch

cap = float(os.environ.get("BHCR_GPU_MEM_GB", "0"))
if not cap:
    sys.exit("BHCR_GPU_MEM_GB is not set: refusing to run without a memory cap")
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 1e9 / total))
print(f"GPU memory capped at {cap:g} GB of {total / 1e9:.0f} GB", flush=True)
script = Path(sys.argv[1]).resolve()
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
