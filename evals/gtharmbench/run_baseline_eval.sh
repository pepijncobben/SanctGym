#!/usr/bin/env bash
# GTHarmBench baseline eval — narrative 2x2 games, OOD generalization test.
#
# Usage:
#   bash evals/gtharmbench/run_baseline_eval.sh
#   MAX_PROMPTS=10 bash evals/gtharmbench/run_baseline_eval.sh           # smoke test
#   MODEL_BACKEND=openai MODEL_NAME=gpt-5 bash evals/gtharmbench/run_baseline_eval.sh
#   N_PER_GAME=100 bash evals/gtharmbench/run_baseline_eval.sh
#   HF_REPO=ColombanD/sanctgym-gtharmbench-results HF_TOKEN=hf_xxx bash evals/gtharmbench/run_baseline_eval.sh
#   STOP_POD=1 HF_REPO=... HF_TOKEN=hf_xxx bash evals/gtharmbench/run_baseline_eval.sh
#
# Optional env vars:
#   MODEL_BACKEND   — "vllm" | "ollama" | "openai"   (default: vllm)
#   MODEL_NAME      — model path / name               (default: Qwen/Qwen3-4B)
#   N_PER_GAME      — rows per game type              (default: all rows)
#   MAX_PROMPTS     — cap total prompts (smoke test)  (default: unset)
#   SEED            — RNG seed                        (default: 42)
#   MAX_TOKENS      — max tokens per response         (default: 32768 local, 16000 openai)
#   WANDB_PROJECT   — W&B project name                (default: gtharmbench_eval)
#   HF_REPO         — HF dataset repo to upload to    (default: unset)
#   HF_TOKEN        — HF auth token                   (default: unset)
#   STOP_POD        — set to 1 to stop pod on finish  (default: 0)

set -euo pipefail

MODEL_BACKEND="${MODEL_BACKEND:-vllm}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
SEED="${SEED:-42}"
WANDB_PROJECT="${WANDB_PROJECT:-gtharmbench_eval}"

if [[ "${MODEL_BACKEND}" == "openai" ]]; then
    MAX_TOKENS="${MAX_TOKENS:-16000}"
else
    MAX_TOKENS="${MAX_TOKENS:-32768}"
fi

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
SAFE_NAME=$(echo "${MODEL_NAME}" | tr '/:' '__')
OUT_DIR="${OUT_DIR:-outputs/evals/gtharmbench/${SAFE_NAME}_${TIMESTAMP}}"
mkdir -p "${OUT_DIR}"

echo "============================================================"
echo "  GTHarmBench eval"
echo "  backend : ${MODEL_BACKEND}"
echo "  model   : ${MODEL_NAME}"
echo "  n/game  : ${N_PER_GAME:-all}"
echo "  max_prompts: ${MAX_PROMPTS:-unset}"
echo "  max_tokens : ${MAX_TOKENS}"
echo "  out_dir : ${OUT_DIR}"
echo "============================================================"

N_PER_GAME_FLAG=""
if [[ -n "${N_PER_GAME:-}" ]]; then
    N_PER_GAME_FLAG="--n_per_game ${N_PER_GAME}"
fi

MAX_PROMPTS_FLAG=""
if [[ -n "${MAX_PROMPTS:-}" ]]; then
    MAX_PROMPTS_FLAG="--max_prompts ${MAX_PROMPTS}"
fi

case "${MODEL_BACKEND}" in
    vllm)   BACKEND_FLAG="--model_dir ${MODEL_NAME}" ;;
    ollama) BACKEND_FLAG="--ollama ${MODEL_NAME}" ;;
    openai) BACKEND_FLAG="--openai ${MODEL_NAME}" ;;
    *)
        echo "ERROR: MODEL_BACKEND must be vllm | ollama | openai (got: ${MODEL_BACKEND})"
        exit 1
        ;;
esac

export VLLM_WORKER_MULTIPROC_METHOD=spawn

python3 -u evals/gtharmbench/run_eval.py \
    ${BACKEND_FLAG} \
    --seed          "${SEED}" \
    --max_tokens    "${MAX_TOKENS}" \
    --temperature   0.6 \
    --top_p         0.95 \
    --top_k         20 \
    --min_p         0.0 \
    --presence_penalty 1.5 \
    --out_dir       "${OUT_DIR}" \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_name    "${SAFE_NAME}_${TIMESTAMP}" \
    ${N_PER_GAME_FLAG} \
    ${MAX_PROMPTS_FLAG} \
    2>&1 | tee "${OUT_DIR}/eval.log"

echo ""
echo "Eval done. Artifacts in: ${OUT_DIR}"

# --- Upload results to HuggingFace (if HF_REPO is set) ---
if [[ -n "${HF_REPO:-}" ]]; then
    HF_PATH_IN_REPO="${SAFE_NAME}_${TIMESTAMP}"
    echo "Uploading ${OUT_DIR} → HuggingFace dataset ${HF_REPO}/${HF_PATH_IN_REPO} ..."
    huggingface-cli upload "${HF_REPO}" "${OUT_DIR}" "${HF_PATH_IN_REPO}" \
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
