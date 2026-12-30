#!/usr/bin/env bash
# Tier 3: SFT of the Tier 2 model. Prefer the laptop ($0) if it fits; this is the cloud path.
# After cloud/setup.sh with DATA=sft DATA_REPO=<hf-user>/smol-smoltalk-sft-bpe32k:
#
#   export HF_TOKEN=hf_...
#   BASE=hf:<hf-user>/gpt2-124m-fineweb/best.pt HUB_MODEL_REPO=<hf-user>/gpt2-124m-chat \
#   INSTANCE=<brev-instance-name> BUDGET_REMAINING=<left> RUN_BUDGET=4 bash cloud/run_tier3.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source "${VENV:-.venv}/bin/activate"

: "${BASE:?set BASE=hf:<hf-user>/<tier2-repo>/best.pt}"
: "${HUB_MODEL_REPO:?set HUB_MODEL_REPO=<hf-user>/<chat-model-repo>}"
: "${RUN_BUDGET:?set RUN_BUDGET (USD cap; Tier 3 phase budget is 5)}"
INSTANCE=${INSTANCE:-<instance-name>}
PRICE=${GPU_PRICE:-1.68}
BUDGET_REMAINING=${BUDGET_REMAINING:-50}
SMOKE_MINUTES=${SMOKE_MINUTES:-3}
OUT=${OUT:-checkpoints/sft}
EXTRA=${EXTRA:-}

stop_banner() {
  echo
  echo "################################################################################"
  echo "#  BILLING CONTINUES UNTIL YOU STOP THE INSTANCE. From your laptop run:"
  echo "#      brev stop ${INSTANCE}   or   brev delete ${INSTANCE}"
  echo "#  Then add this session to READ/COSTS.md using the times in the Brev console."
  echo "################################################################################"
}
trap stop_banner EXIT

COMMON=(--preset sft --gpu_price_per_hour "${PRICE}" --budget_remaining_usd "${BUDGET_REMAINING}"
        --max_budget_usd "${RUN_BUDGET}")
if [ -f "${OUT}/last.pt" ]; then
  # shellcheck disable=SC2086
  python scripts/train.py --resume --out_dir "${OUT}" --hub_repo "${HUB_MODEL_REPO}" \
      --max_budget_usd "${RUN_BUDGET}" ${EXTRA}
  exit 0
fi

# shellcheck disable=SC2086
python scripts/train.py "${COMMON[@]}" --init_from "${BASE}" --smoke_minutes "${SMOKE_MINUTES}" \
    --out_dir checkpoints/sft_smoke ${EXTRA}
read -r -p "Start the SFT run (cap \$${RUN_BUDGET})? Type YES to continue: " ANSWER
[ "${ANSWER}" = "YES" ] || { echo "not started."; exit 1; }
# shellcheck disable=SC2086
python scripts/train.py "${COMMON[@]}" --init_from "${BASE}" --out_dir "${OUT}" --hub_repo "${HUB_MODEL_REPO}" ${EXTRA}
echo "Tier 3 finished. Checkpoints: https://huggingface.co/${HUB_MODEL_REPO}"
