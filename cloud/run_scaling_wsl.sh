#!/usr/bin/env bash
# Scaling-law sweep on the laptop GPU inside WSL2 (torch.compile needs Linux). Resumable: rerun it.
#   wsl -d Ubuntu -- bash /mnt/c/dev/llm-from-scratch/cloud/run_scaling_wsl.sh
# Plot on Windows afterwards: python scripts/plot_logs.py scaling checkpoints/scaling --out docs/img/scaling.png
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${VENV:-$HOME/llm-venv}/bin/activate"
export PYTHONUNBUFFERED=1
python scripts/scaling.py "$@" -- --compile true
