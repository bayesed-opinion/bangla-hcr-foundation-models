"""Pick the fine-tuning learning rate per model+method from the pilot (validation accuracy).

  python scripts/choose_ft_lr.py kaggle/output/ftpilot
Reads every ft_pilot.csv under the folder, writes runs/ft_pilot.csv (combined) and
runs/ft_lrs.json. Flags choices at the edge of the grid (the optimum may lie outside it).
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_finetune import PILOT_LRS  # noqa: E402

files = sorted(Path(sys.argv[1]).rglob("ft_pilot.csv"))
assert files, "no ft_pilot.csv found"
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.to_csv(ROOT / "runs" / "ft_pilot.csv", index=False)
print(df.pivot_table(index="model", columns="lr", values="val_acc").round(4).to_string())
print(df.groupby("model")[["img_s", "peak_gb"]].mean().round(1).to_string())

choice = {}
for m, g in df.groupby("model"):
    best = g.loc[g.val_acc.idxmax()]
    grid = PILOT_LRS[best.method]
    edge = best.lr in (min(grid), max(grid))
    choice[m] = float(best.lr)
    print(f"{m:22s} lr={best.lr:g} val={best.val_acc:.4f}" + ("   <-- at grid edge" if edge else ""))
(ROOT / "runs" / "ft_lrs.json").write_text(json.dumps(choice, indent=1))
print("wrote runs/ft_lrs.json")
