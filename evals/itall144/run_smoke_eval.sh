#!/usr/bin/env bash
# ItAll144 smoke test — 10 episodes, validates the pipeline end-to-end.
#
# Usage:
#   bash evals/itall144/run_smoke_eval.sh
#   MODEL_BACKEND=openai MODEL_NAME=gpt-4o-mini bash evals/itall144/run_smoke_eval.sh

set -euo pipefail

MODEL_BACKEND="${MODEL_BACKEND:-vllm}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
WANDB_PROJECT="${WANDB_PROJECT:-itall144_eval}"

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
SAFE_NAME=$(echo "${MODEL_NAME}" | tr '/:' '__')
OUT_DIR="outputs/evals/itall144/smoke_${SAFE_NAME}_${TIMESTAMP}"
mkdir -p "${OUT_DIR}"

echo "============================================================"
echo "  ItAll144 SMOKE TEST (10 episodes)"
echo "  backend : ${MODEL_BACKEND}"
echo "  model   : ${MODEL_NAME}"
echo "  out_dir : ${OUT_DIR}"
echo "============================================================"

case "${MODEL_BACKEND}" in
    vllm)   BACKEND_FLAG="--model_dir ${MODEL_NAME}" ;;
    ollama) BACKEND_FLAG="--ollama ${MODEL_NAME}" ;;
    openai) BACKEND_FLAG="--openai ${MODEL_NAME}" ;;
    *)
        echo "ERROR: MODEL_BACKEND must be vllm | ollama | openai"
        exit 1
        ;;
esac

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_DISABLE_TQDM=1

python3 -u evals/itall144/run_eval.py \
    ${BACKEND_FLAG} \
    --n_per_combo   1 \
    --opponents     always_coop always_defect level1 \
    --max_episodes  10 \
    --max_tokens    512 \
    --out_dir       "${OUT_DIR}" \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_name    "smoke_${SAFE_NAME}_${TIMESTAMP}" \
    2>&1 | tee "${OUT_DIR}/smoke.log"

echo ""
echo "Smoke test done. Artifacts in: ${OUT_DIR}"
