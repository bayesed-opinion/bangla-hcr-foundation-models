"""Project paths, overridable by environment variables (used when running on Kaggle)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("BHCR_DATA", ROOT / "data" / "processed"))      # <dataset>.npz
FEATURES = Path(os.environ.get("BHCR_FEATURES", ROOT / "features"))        # <tag>/<model>/<dataset>.npz
RUNS = Path(os.environ.get("BHCR_RUNS", ROOT / "runs"))                    # results
DATASETS = ["banglalekha", "ekush", "aibangla"]
