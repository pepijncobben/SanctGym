#!/usr/bin/env bash
# Source this file at the start of every SSH session: `source scripts/activate.sh`
# Sets up the SanctGym Python env, prints GPU + W&B status, and applies the
# transformer-engine CUDA-init-race workaround.

# 1. Activate the Python environment.
#    On the personal B200 box (port 47504): we use a separate venv `~/sanctgym-env`
#    so we don't clobber the FA4-enabled `~/arth-fast` env.
#    On the verlai/verl Docker pod: this file is a no-op (system Python is already correct).
if [ -f "$HOME/sanctgym-env/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$HOME/sanctgym-env/bin/activate"
fi

# 2. W&B credentials.
#    Prefer ~/.wandb_api_key (gitignored) over inline export. Set WANDB_MODE=disabled
#    if no key is found, so smoke tests still run with logger=console.
if [ -z "${WANDB_API_KEY:-}" ] && [ -f "$HOME/.wandb_api_key" ]; then
  export WANDB_API_KEY="$(cat "$HOME/.wandb_api_key")"
fi
if [ -z "${WANDB_API_KEY:-}" ]; then
  export WANDB_MODE=disabled
fi

# 3. transformer-engine CUDA init race workaround (required on A100 SXM4 / vLLM 0.17 path).
#    Removes TE/megatron-core if present in the active Python env. Harmless if absent.
pip uninstall -y transformer-engine megatron-core 2>/dev/null || true

# 4. Status summary.
echo "=== SanctGym environment ==="
python -c "import sys; print(f'python: {sys.version.split()[0]}'); print(f'venv:   {sys.prefix}')" 2>/dev/null
python -c "import torch, vllm; print(f'torch:  {torch.__version__} (cuda {torch.version.cuda})'); print(f'vllm:   {vllm.__version__}')" 2>/dev/null
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "--- GPUs ---"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
fi
if [ -n "${WANDB_API_KEY:-}" ]; then
  echo "wandb:  enabled"
else
  echo "wandb:  DISABLED (no \$WANDB_API_KEY and no ~/.wandb_api_key)"
fi
echo "==========================="
