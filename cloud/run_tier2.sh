#!/usr/bin/env bash
# Tier 2: GPT-2-small shape on FineWeb-Edu. Run inside tmux on the instance after cloud/setup.sh.
#
#   export HF_TOKEN=hf_...
#   HUB_MODEL_REPO=<hf-user>/gpt2-124m-fineweb INSTANCE=<brev-instance-name> \
#   BUDGET_REMAINING=50 RUN_BUDGET=18 bash cloud/run_tier2.sh
#
# Flow: (resume if a checkpoint exists) | 5-min smoke test -> cost report -> you type YES
#       -> full run with --max_budget_usd RUN_BUDGET, checkpoints pushed to HUB_MODEL_REPO
#       -> the STOP/DELETE commands are printed on every exit, success or failure.
# Evaluation happens afterwards on the laptop ($0): see READ/RUNBOOK.md.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${VENV:-.venv}/bin/activate"

: "${HUB_MODEL_REPO:?set HUB_MODEL_REPO=<hf-user>/<model-repo> (private, created if missing)}"
: "${RUN_BUDGET:?set RUN_BUDGET (USD cap for this run; Tier 2 phase budget is 20)}"
INSTANCE=${INSTANCE:-<instance-name>}
PRICE=${GPU_PRICE:-1.68}
BUDGET_REMAINING=${BUDGET_REMAINING:-50}
SMOKE_MINUTES=${SMOKE_MINUTES:-5}
OUT=${OUT:-checkpoints/gpt2_124m}
EXTRA=${EXTRA:-}   # e.g. EXTRA="--micro_batch_size 16" if the smoke test runs out of memory

stop_banner() {
  echo
  echo "################################################################################"
  echo "#  BILLING CONTINUES UNTIL YOU STOP THE INSTANCE. From your laptop run:"
  echo "#      brev stop ${INSTANCE}      (keeps the disk; storage may still be billed)"
  echo "#      brev delete ${INSTANCE}    (removes everything; checkpoints are on the Hub)"
  echo "#  Then add this session to READ/COSTS.md using the times in the Brev console."
  echo "################################################################################"
}
trap stop_banner EXIT

NGPU=$(nvidia-smi -L | wc -l)
if [ "${NGPU}" -gt 1 ]; then LAUNCH=(torchrun --standalone --nproc_per_node "${NGPU}"); else LAUNCH=(python); fi
COMMON=(--gpu_price_per_hour "${PRICE}" --budget_remaining_usd "${BUDGET_REMAINING}")

if [ -f "${OUT}/last.pt" ]; then
  echo "found ${OUT}/last.pt -> exact resume (no smoke test needed: this config already ran here)"
  "${LAUNCH[@]}" scripts/train.py --resume --out_dir "${OUT}" --hub_repo "${HUB_MODEL_REPO}" \
      --max_budget_usd "${RUN_BUDGET}" "${COMMON[@]}" ${EXTRA}
  exit 0
fi

echo "=== smoke test: ${SMOKE_MINUTES} min on ${NGPU} GPU(s) @ \$${PRICE}/h each"
# shellcheck disable=SC2086
"${LAUNCH[@]}" scripts/train.py --preset gpt2_124m --smoke_minutes "${SMOKE_MINUTES}" \
    --out_dir checkpoints/smoke --max_budget_usd "${RUN_BUDGET}" "${COMMON[@]}" ${EXTRA}

echo
read -r -p "Start the full Tier 2 run (cap \$${RUN_BUDGET})? Type YES to continue: " ANSWER
if [ "${ANSWER}" != "YES" ]; then
  echo "not started."
  exit 1
fi

# shellcheck disable=SC2086
"${LAUNCH[@]}" scripts/train.py --preset gpt2_124m --out_dir "${OUT}" --hub_repo "${HUB_MODEL_REPO}" \
    --max_budget_usd "${RUN_BUDGET}" "${COMMON[@]}" ${EXTRA}
echo "Tier 2 finished. Checkpoints: https://huggingface.co/${HUB_MODEL_REPO}"
