#!/usr/bin/env bash
# Overnight ablation sweep on the laptop GPU inside WSL2 (torch.compile needs Linux). Resumable: rerun it.
#   wsl -d Ubuntu -- bash /mnt/c/dev/llm-from-scratch/cloud/run_ablations_wsl.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${VENV:-$HOME/llm-venv}/bin/activate"
export PYTHONUNBUFFERED=1
python scripts/ablate.py "$@" -- --compile true
python scripts/plot_logs.py ablation checkpoints/ablation --out docs/img/ablation.png
