#!/usr/bin/env bash
# ItAll144 baseline evaluation — iterated 2×2 games, no training.
#
# Runs full multi-round episodes against rule-based opponents across all 144
# ordinal game types and logs results to W&B.
#
# Supported backends (pick one):
#   --model_dir  <hf_path>     vLLM (GPU, RunPod)
#   --ollama     <model_name>  Ollama (local)
#   --openai     <model_name>  OpenAI API (needs OPENAI_API_KEY)
#
# Usage — Qwen3-4B-Instruct (RunPod):
#   bash evals/itall144/run_baseline_eval.sh
#
# Usage — OpenAI model:
#   MODEL_BACKEND=openai MODEL_NAME=gpt-5 bash evals/itall144/run_baseline_eval.sh
#
# Usage — ablation (no opponent description):
#   NO_OPPONENT_DESCRIPTION=1 bash evals/itall144/run_baseline_eval.sh
#
# Required env vars:
#   WANDB_API_KEY   — set to enable W&B logging (skipped if absent)
#   OPENAI_API_KEY  — required when MODEL_BACKEND=openai
#
# Optional env vars:
#   MODEL_BACKEND          — "vllm" | "ollama" | "openai"   (default: vllm)
#   MODEL_NAME             — model path / name               (default: Qwen/Qwen3-4B-Instruct)
#   N_PER_COMBO            — episodes per (game × opponent)  (default: 5)
#   OPPONENTS              — space-separated list            (default: all 7)
#   SEED                   — RNG seed                        (default: 42)
#   MAX_TOKENS             — max tokens per response         (default: 16000 for API, 32768 for local)
#   WANDB_PROJECT          — W&B project name                (default: itall144_eval)
#   OUT_DIR                — output directory                (default: auto)
#   NO_OPPONENT_DESCRIPTION— set to 1 to strip opponent descriptions (ablation)
#   STOP_POD               — set to 1 to stop RunPod after eval

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_BACKEND="${MODEL_BACKEND:-vllm}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
N_PER_COMBO="${N_PER_COMBO:-5}"
OPPONENTS="${OPPONENTS:-tit_for_tat grim_trigger always_coop always_defect pavlov fictitious_play level1}"
SEED="${SEED:-42}"
WANDB_PROJECT="${WANDB_PROJECT:-itall144_eval}"

if [[ "${MODEL_BACKEND}" == "openai" ]]; then
    MAX_TOKENS="${MAX_TOKENS:-16000}"
else
    MAX_TOKENS="${MAX_TOKENS:-32768}"
fi

# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------
TIMESTAMP=$(date +%Y%m%d.%H%M%S)
SAFE_NAME=$(echo "${MODEL_NAME}" | tr '/:' '__')
OUT_DIR="${OUT_DIR:-outputs/evals/itall144/${SAFE_NAME}_${TIMESTAMP}}"
mkdir -p "${OUT_DIR}"

N_COMBOS=$(echo "${OPPONENTS}" | wc -w)
TOTAL=$((N_PER_COMBO * 144 * N_COMBOS))

echo "============================================================"
echo "  ItAll144 baseline eval"
echo "  backend   : ${MODEL_BACKEND}"
echo "  model     : ${MODEL_NAME}"
echo "  opponents : ${OPPONENTS}"
echo "  n/combo   : ${N_PER_COMBO}  (total episodes: ${TOTAL})"
echo "  max_tokens: ${MAX_TOKENS}"
echo "  no_opp_desc: ${NO_OPPONENT_DESCRIPTION:-0}"
echo "  out_dir   : ${OUT_DIR}"
echo "============================================================"

# ---------------------------------------------------------------------------
# Build backend flag
# ---------------------------------------------------------------------------
case "${MODEL_BACKEND}" in
    vllm)   BACKEND_FLAG="--model_dir ${MODEL_NAME}" ;;
    ollama) BACKEND_FLAG="--ollama ${MODEL_NAME}" ;;
    openai) BACKEND_FLAG="--openai ${MODEL_NAME}" ;;
    *)
        echo "ERROR: MODEL_BACKEND must be vllm | ollama | openai (got: ${MODEL_BACKEND})"
        exit 1
        ;;
esac

NO_OPP_FLAG=""
if [[ "${NO_OPPONENT_DESCRIPTION:-0}" == "1" ]]; then
    NO_OPP_FLAG="--no_opponent_description"
fi

# vLLM requires spawn to avoid CUDA re-init error in subprocesses
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# ---------------------------------------------------------------------------
# Run eval
# ---------------------------------------------------------------------------
python3 evals/itall144/run_eval.py \
    ${BACKEND_FLAG} \
    --n_per_combo   "${N_PER_COMBO}" \
    --opponents     ${OPPONENTS} \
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
    ${NO_OPP_FLAG} \
    2>&1 | tee "${OUT_DIR}/eval.log"

echo ""
echo "Done. Artifacts in: ${OUT_DIR}"

# --- Upload results to HuggingFace (if HF_REPO is set) ---
if [[ -n "${HF_REPO:-}" ]]; then
    echo "Uploading ${OUT_DIR} → HuggingFace dataset ${HF_REPO} ..."
    HF_PATH=$(basename "${OUT_DIR}")
    huggingface-cli upload "${HF_REPO}" "${OUT_DIR}" "${HF_PATH}" \
        --repo-type dataset --private \
        ${HF_TOKEN:+--token "${HF_TOKEN}"}
    echo "Upload done."
else
    echo "(Set HF_REPO=<user>/<repo> to upload results to HuggingFace automatically.)"
fi

if [[ "${STOP_POD:-0}" == "1" ]]; then
    echo "Stopping pod ${RUNPOD_POD_ID} …"
    runpodctl stop pod "${RUNPOD_POD_ID}"
fi
