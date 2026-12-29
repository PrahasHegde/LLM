#!/usr/bin/env bash
# Pre-flight checklist on the laptop ($0) before any cloud spend. Exits non-zero on the first failure.
#
#   bash cloud/preflight.sh                                    # everything except the Hub test
#   HUB_TEST_REPO=<hf-user>/llm-preflight bash cloud/preflight.sh   # + Hub push (repo deleted after)
#
# DEVICE=cpu (default) keeps the GPU free; the GPU path itself is exercised by the laptop presets.
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${DEVICE:-cpu}
DATA=${DATA:-data/fineweb}
WORK=${WORK:-checkpoints/preflight}
PY=${PY:-python}
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
T0=$(date +%s)
step() { echo; echo "=== [$(( $(date +%s) - T0 ))s] $*"; }
rm -rf "${WORK}"

# Tier 2 shape on the real data, tiny batch. HellaSwag hook limited to 50 examples.
RUN=(scripts/train.py --preset gpt2_124m --data_dir "${DATA}" --device "${DEVICE}" --compile false
     --max_tokens 0 --max_steps 20 --micro_batch_size 2 --total_batch_tokens 4096 --warmup_steps 5
     --eval_interval 10 --eval_iters 2 --log_interval 5 --sample_tokens 16 --hellaswag_limit 50
     --hellaswag_every_tokens 40960)

step "1/7 unit tests"
${PY} -m pytest -q -p no:dash -x

step "2/7 shard integrity (${DATA})"
${PY} scripts/check_shards.py "${DATA}"

step "3/7 20-step run, uninterrupted"
${PY} "${RUN[@]}" --out_dir "${WORK}/full"

step "4/7 same run interrupted after 10 steps, then --resume"
${PY} "${RUN[@]}" --out_dir "${WORK}/split" --stop_after_steps 10
${PY} scripts/train.py --resume --out_dir "${WORK}/split" --stop_after_steps 0
${PY} - "${WORK}" <<'EOF'
import sys, torch
w = sys.argv[1]
a = torch.load(f"{w}/full/last.pt", weights_only=False)
b = torch.load(f"{w}/split/last.pt", weights_only=False)
assert a["step"] == b["step"] == 20, (a["step"], b["step"])
assert a["loader"] == b["loader"], (a["loader"], b["loader"])
bad = [k for k in a["model"] if not torch.equal(a["model"][k], b["model"][k])]
print("resume: bit-exact model, optimizer step and loader state" if not bad else f"MISMATCH in {bad[:5]}")
sys.exit(1 if bad else 0)
EOF

step "5/7 smoke-test report (30 s) on the Tier 2 shape"
${PY} "${RUN[@]}" --out_dir "${WORK}/smoke" --max_steps 1000 --smoke_minutes 0.5 --gpu_price_per_hour 1.68
test -s "${WORK}/smoke/smoke_report.json"

step "6/7 evaluation path with the 32k tokenizer (checkpoint + OpenAI GPT-2, small slices)"
${PY} scripts/evaluate.py --model "${WORK}/full/best.pt" --model gpt2 --data_dir "${DATA}" --device "${DEVICE}" \
    --tasks val,hellaswag,samples --val_tokens 20000 --hellaswag_limit 20 --prompts web --max_new_tokens 12 \
    --out_dir "${WORK}/eval"

if [ -n "${HUB_TEST_REPO:-}" ]; then
  step "7/7 Hub push -> ${HUB_TEST_REPO} (private, deleted afterwards)"
  ${PY} scripts/train.py --preset debug --max_steps 10 --sample_tokens 0 --out_dir "${WORK}/hub" --hub_repo "${HUB_TEST_REPO}"
  ${PY} - "${HUB_TEST_REPO}" <<'EOF'
import sys
from huggingface_hub import HfApi
api, repo = HfApi(), sys.argv[1]
info = api.model_info(repo)
files = sorted(s.rfilename for s in info.siblings)
need = {"last.pt", "best.pt", "config.json", "log.csv", "tokenizer.json"}
missing = need - set(files)
print(f"hub: private={info.private} files={files}")
api.delete_repo(repo)
print(f"deleted {repo}")
sys.exit(1 if missing or not info.private else 0)
EOF
else
  step "7/7 Hub push: skipped (set HUB_TEST_REPO=<hf-user>/llm-preflight)"
fi

step "PRE-FLIGHT PASSED in $(( $(date +%s) - T0 ))s"
