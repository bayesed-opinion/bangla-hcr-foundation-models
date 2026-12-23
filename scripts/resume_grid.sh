#!/usr/bin/env bash
# (Re)start the fine-tuning grid after a container restart. Safe to run any time:
# if the grid is already running it only prints the status.
#   bash scripts/resume_grid.sh
# The grid resumes from the last finished run of each task (runs in progress at the restart are redone).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
if pgrep -u "$(id -u)" -f "^python -u scripts/a100_grid.py" >/dev/null; then
  echo "grid is already running:"
else
  [ -f runs/a100/BUDGET_GB ] || { echo "runs/a100/BUDGET_GB missing: write the project GPU budget there first"; exit 1; }
  rm -f runs/a100/STOP
  tmux kill-session -t bhcr-grid 2>/dev/null || true
  tmux new-session -d -s bhcr-grid "cd '$ROOT' && . .venv/bin/activate && export TMPDIR='$ROOT/.tmp' && \
    python -u scripts/a100_grid.py 2>&1 | tee -a runs/a100/grid.log; echo GRID-EXITED; exec bash"
  echo "$(date -u '+%F %T') restarted" >> runs/a100/restarts.log
  sleep 15
  echo "grid started in tmux session 'bhcr-grid' (budget $(cat runs/a100/BUDGET_GB) GB):"
fi
cat runs/a100/status.json 2>/dev/null; echo
tail -n 3 runs/a100/grid.log 2>/dev/null || true
