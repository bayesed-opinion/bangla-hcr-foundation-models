#!/usr/bin/env bash
# One-time setup on a Linux GPU server (e.g. the shared A100). Run from the project folder:
#   bash scripts/setup_server.sh
# Creates .venv here (nothing outside this folder is touched apart from uv's/pip's download cache),
# installs the packages and checks the GPU with a real computation.
# torch: TORCH_INDEX picks the CUDA build. The default (cu128) runs on drivers >= 525 through CUDA
# minor-version compatibility; if the check fails, retry with
#   TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/setup_server.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
PYVER="${PYVER:-3.12}"
# keep temporary build files off the (small, shared) root disk
mkdir -p .tmp && export TMPDIR="$PWD/.tmp"

nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv
PKGS=("transformers==5.27.1" "timm==1.0.32" huggingface-hub safetensors scikit-learn numpy pandas matplotlib tqdm)
if command -v uv >/dev/null; then
  uv venv --python "$PYVER" .venv
  . .venv/bin/activate
  uv pip install torch torchvision --index-url "$TORCH_INDEX"
  uv pip install "${PKGS[@]}"
else
  python3 -m venv .venv
  . .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install torch torchvision --index-url "$TORCH_INDEX"
  python -m pip install "${PKGS[@]}"
fi
# transformers/timm pinned: the LoRA target-module names (src/finetune.py) were checked on these versions
python - <<'EOF'
import torch, transformers, timm
assert torch.cuda.is_available(), "CUDA not available: wrong torch wheel for this driver?"
p = torch.cuda.get_device_properties(0)
a = torch.randn(1024, 1024, device="cuda")
with torch.autocast("cuda", dtype=torch.float16):
    b = (a @ a).float()
assert torch.isfinite(b).all() and abs(b.mean().item()) < 10, "GPU computation check failed"
print(f"OK torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}, "
      f"timm {timm.__version__}, GPU {p.name} {p.total_memory / 1e9:.0f} GB")
EOF
echo "Next: python scripts/a100_grid.py --smoke   (downloads ~2 GB of model weights into .hf_cache/)"
