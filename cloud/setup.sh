#!/usr/bin/env bash
# Fresh GPU instance -> ready to train, non-interactive, pinned versions. Target: < 10 minutes.
#
# Usage (from the repo root):
#   export HF_TOKEN=hf_...                 # read access to your private dataset repos
#   DATA_REPO=<hf-user>/fineweb-edu-2.5B-bpe32k bash cloud/setup.sh
#
# Environment:
#   DATA_REPO   HF dataset repo with the token shards (unset or DATA=none: skip download)
#   DATA        fineweb (-> data/fineweb, default) | sft (-> data/sft) | none
#   VENV        virtualenv path (default .venv)
#   RUN_TESTS   1 (default) runs the fast CPU tests; 0 skips them
set -euo pipefail
T0=$(date +%s)
cd "$(dirname "$0")/.."

UV_VERSION=0.5.11
PYTHON_VERSION=3.11
TORCH_VERSION=2.5.1
TORCH_INDEX=https://download.pytorch.org/whl/cu121
VENV=${VENV:-.venv}
DATA=${DATA:-fineweb}
RUN_TESTS=${RUN_TESTS:-1}
step() { echo; echo "=== [$(( $(date +%s) - T0 ))s] $*"; }

step "GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "(no NVIDIA GPU visible)"

step "C compiler (Triton, used by torch.compile, builds small launchers at runtime)"
if command -v gcc >/dev/null; then
  gcc --version | head -1
elif sudo -n true 2>/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential >/dev/null
  gcc --version | head -1
else
  echo "no gcc and no passwordless sudo: will use Zig's C compiler from PyPI inside the venv"
  NEED_ZIG_CC=1
fi

step "uv ${UV_VERSION} + Python ${PYTHON_VERSION}"
if ! command -v uv >/dev/null || [ "$(uv --version | awk '{print $2}')" != "${UV_VERSION}" ]; then
  curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | env UV_NO_MODIFY_PATH=1 sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
uv venv --python "${PYTHON_VERSION}" "${VENV}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

step "torch ${TORCH_VERSION} (CUDA 12.1 wheels) + training requirements"
uv pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}"
uv pip install -r cloud/requirements-cloud.txt
uv pip install -e . --no-deps
if [ "${NEED_ZIG_CC:-0}" = "1" ]; then
  # Triton looks for gcc/clang on PATH; a venv-local 'gcc' wrapper is found without setting CC.
  uv pip install ziglang==0.13.0
  printf '#!/usr/bin/env bash\nexec python -m ziglang cc "$@"\n' > "${VENV}/bin/gcc"
  chmod +x "${VENV}/bin/gcc"
  echo "C compiler: $("${VENV}/bin/gcc" --version | head -1) (zig cc)"
fi
python - <<'EOF'
import torch
print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}", end="")
if torch.cuda.is_available():
    print(f" | {torch.cuda.device_count()}x {torch.cuda.get_device_name(0)} | bf16: {torch.cuda.is_bf16_supported()}")
else:
    print()
EOF

if [ "${DATA}" != "none" ] && [ -n "${DATA_REPO:-}" ]; then
  step "data: ${DATA_REPO} -> data/${DATA}"
  python - "${DATA_REPO}" "data/${DATA}" <<'EOF'
import sys, time
from huggingface_hub import snapshot_download
t = time.time()
p = snapshot_download(repo_id=sys.argv[1], repo_type="dataset", local_dir=sys.argv[2])
print(f"downloaded to {p} in {time.time() - t:.0f}s")
EOF
  du -sh "data/${DATA}"
else
  step "data: skipped (DATA=${DATA}, DATA_REPO=${DATA_REPO:-unset})"
fi

step "HellaSwag (pre-download so training never waits on it)"
python -c "from llm.evaluate import load_hellaswag; print(len(load_hellaswag()), 'examples')"

step "torch.compile check (fails here, not at the start of a paid run)"
if python - <<'EOF'
import torch
if not torch.cuda.is_available():
    print("no CUDA: skipped")
else:
    f = torch.compile(lambda x: torch.sin(x) * 2)
    assert torch.allclose(f(torch.ones(8, device="cuda")), torch.sin(torch.ones(8, device="cuda")) * 2)
    print("torch.compile OK")
EOF
then :; else
  echo "######## torch.compile FAILED: fix it, or pass EXTRA=\"--compile false\" to the run scripts ########"
fi

if [ "${RUN_TESTS}" = "1" ]; then
  step "fast tests (model, data, trainer)"
  python -m pytest -q -x tests/test_model.py tests/test_data.py tests/test_trainer.py
fi

step "done in $(( $(date +%s) - T0 ))s. Next: tmux new -s train, then bash cloud/run_tier2.sh"
