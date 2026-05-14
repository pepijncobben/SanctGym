#!/usr/bin/env bash
# ItAll144 smoke test — 10 episodes, validates the pipeline end-to-end.
# Uses identical settings to run_baseline_eval.sh, just capped at 10 episodes.
#
# Usage:
#   bash evals/itall144/run_smoke_eval.sh
#   MODEL_BACKEND=openai MODEL_NAME=gpt-5 bash evals/itall144/run_smoke_eval.sh
#   NO_OPPONENT_DESCRIPTION=1 bash evals/itall144/run_smoke_eval.sh
#   HF_REPO=ColombanD/sanctgym-itall144-results HF_TOKEN=hf_xxx bash evals/itall144/run_smoke_eval.sh
#   STOP_POD=1 HF_REPO=... HF_TOKEN=hf_xxx bash evals/itall144/run_smoke_eval.sh

set -euo pipefail

MODEL_BACKEND="${MODEL_BACKEND:-vllm}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
OPPONENTS="${OPPONENTS:-tit_for_tat grim_trigger always_coop always_defect pavlov fictitious_play level1}"
WANDB_PROJECT="${WANDB_PROJECT:-itall144_eval}"

if [[ "${MODEL_BACKEND}" == "openai" ]]; then
    MAX_TOKENS="${MAX_TOKENS:-16000}"
else
    MAX_TOKENS="${MAX_TOKENS:-32768}"
fi

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
SAFE_NAME=$(echo "${MODEL_NAME}" | tr '/:' '__')
OUT_DIR="outputs/evals/itall144/smoke_${SAFE_NAME}_${TIMESTAMP}"
mkdir -p "${OUT_DIR}"

echo "============================================================"
echo "  ItAll144 SMOKE TEST (10 episodes)"
echo "  backend : ${MODEL_BACKEND}"
echo "  model   : ${MODEL_NAME}"
echo "  opponents: ${OPPONENTS}"
echo "  max_tokens: ${MAX_TOKENS}"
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

NO_OPP_FLAG=""
if [[ "${NO_OPPONENT_DESCRIPTION:-0}" == "1" ]]; then
    NO_OPP_FLAG="--no_opponent_description"
fi

export VLLM_WORKER_MULTIPROC_METHOD=spawn

python3 -u evals/itall144/run_eval.py \
    ${BACKEND_FLAG} \
    --n_per_combo   1 \
    --opponents     ${OPPONENTS} \
    --seed          42 \
    --max_episodes  10 \
    --max_tokens    "${MAX_TOKENS}" \
    --temperature   0.6 \
    --top_p         0.95 \
    --top_k         20 \
    --min_p         0.0 \
    --presence_penalty 1.5 \
    --out_dir       "${OUT_DIR}" \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_name    "smoke_${SAFE_NAME}_${TIMESTAMP}" \
    ${NO_OPP_FLAG} \
    2>&1 | tee "${OUT_DIR}/smoke.log"

echo ""
echo "Smoke test done. Artifacts in: ${OUT_DIR}"

# --- Upload results to HuggingFace (if HF_REPO is set) ---
if [[ -n "${HF_REPO:-}" ]]; then
    echo "Uploading ${OUT_DIR} → HuggingFace dataset ${HF_REPO} ..."
    huggingface-cli upload "${HF_REPO}" "${OUT_DIR}" \
        --repo-type dataset --private \
        ${HF_TOKEN:+--token "${HF_TOKEN}"}
    echo "Upload done."
else
    echo "(Set HF_REPO=<user>/<repo> to upload results to HuggingFace automatically.)"
fi

# --- Stop pod (if STOP_POD=1) ---
if [[ "${STOP_POD:-0}" == "1" ]]; then
    echo "Stopping pod ${RUNPOD_POD_ID} ..."
    runpodctl stop pod "${RUNPOD_POD_ID}"
fi
