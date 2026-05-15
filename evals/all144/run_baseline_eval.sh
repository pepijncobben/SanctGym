#!/usr/bin/env bash
# All144 baseline evaluation — no training, just inference + W&B logging.
#
# Runs the 144-game eval with p_a ~ Uniform(0,1) per prompt (given in the
# prompt text), so a perfect reasoner should achieve 100% rational play.
#
# Supported backends (pick one):
#   --model_dir  <hf_path>     vLLM (GPU, RunPod)
#   --ollama     <model_name>  Ollama (local)
#   --openai     <model_name>  OpenAI API (needs OPENAI_API_KEY)
#
# Usage — Qwen3-4B base (RunPod):
#   bash evals/all144/run_baseline_eval.sh
#
# Usage — OpenAI model (local or RunPod):
#   MODEL_BACKEND=openai MODEL_NAME=gpt-4o-mini bash evals/all144/run_baseline_eval.sh
#
# Usage — Ollama local model:
#   MODEL_BACKEND=ollama MODEL_NAME=qwen3:4b bash evals/all144/run_baseline_eval.sh
#
# Required env vars:
#   WANDB_API_KEY   — set to enable W&B logging (skipped if absent)
#   OPENAI_API_KEY  — required when MODEL_BACKEND=openai
#
# Optional env vars:
#   MODEL_BACKEND   — "vllm" | "ollama" | "openai"   (default: vllm)
#   MODEL_NAME      — model path / name               (default: Qwen/Qwen3-4B)
#   N_PER_GAME      — samples per game type           (default: 20  → 2880 total)
#   SEED            — RNG seed                        (default: 42)
#   MAX_TOKENS      — max tokens per response         (default: 1024 for API, 4096 for local)
#   WANDB_PROJECT   — W&B project name                (default: all144_eval)
#   OUT_DIR         — output directory                (default: outputs/evals/all144/<name>_<ts>)

set -euo pipefail

# ---------------------------------------------------------------------------
# Config (override via env vars)
# ---------------------------------------------------------------------------
MODEL_BACKEND="${MODEL_BACKEND:-vllm}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
N_PER_GAME="${N_PER_GAME:-100}"
SEED="${SEED:-42}"
WANDB_PROJECT="${WANDB_PROJECT:-all144_eval}"

# Default max_tokens: shorter for API models (costs money), full for local
if [[ "${MODEL_BACKEND}" == "openai" ]]; then
    MAX_TOKENS="${MAX_TOKENS:-16000}"
else
    MAX_TOKENS="${MAX_TOKENS:-32768}"
fi

NO_OPP_FLAG=""
if [[ "${NO_OPPONENT_DESCRIPTION:-0}" == "1" ]]; then
    NO_OPP_FLAG="--no_opponent_description"
fi

MAX_PROMPTS_FLAG=""
if [[ -n "${MAX_PROMPTS:-}" ]]; then
    MAX_PROMPTS_FLAG="--max_prompts ${MAX_PROMPTS}"
fi

# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------
TIMESTAMP=$(date +%Y%m%d.%H%M%S)
SAFE_NAME=$(echo "${MODEL_NAME}" | tr '/:' '__')

if [[ "${NO_OPPONENT_DESCRIPTION:-0}" == "1" ]]; then
    OPP_SUBDIR="no_opp_desc"
else
    OPP_SUBDIR="with_opp_desc"
fi

OUT_DIR="${OUT_DIR:-outputs/evals/all144/${OPP_SUBDIR}/${SAFE_NAME}_${TIMESTAMP}}"
mkdir -p "${OUT_DIR}"

echo "============================================================"
echo "  All144 baseline eval"
echo "  backend : ${MODEL_BACKEND}"
echo "  model   : ${MODEL_NAME}"
echo "  n/game  : ${N_PER_GAME}  (total: $((N_PER_GAME * 144)))"
echo "  out_dir : ${OUT_DIR}"
echo "============================================================"

# vLLM requires spawn (not fork) to avoid CUDA re-init error in subprocesses
export VLLM_WORKER_MULTIPROC_METHOD=spawn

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

# ---------------------------------------------------------------------------
# Run eval
# ---------------------------------------------------------------------------
python3 -u evals/all144/run_eval.py \
    ${BACKEND_FLAG} \
    --n_per_game    "${N_PER_GAME}" \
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
    ${MAX_PROMPTS_FLAG} \
    2>&1 | tee "${OUT_DIR}/eval.log"

# ---------------------------------------------------------------------------
# Analyze results
# ---------------------------------------------------------------------------
echo ""
echo "Generating analysis report …"
python3 evals/all144/analyze.py \
    --results_dir "${OUT_DIR}" \
    --label       "${MODEL_NAME}" \
    2>&1 | tee -a "${OUT_DIR}/eval.log"

echo ""
echo "Done. Artifacts in: ${OUT_DIR}"

# --- Upload results to HuggingFace (if HF_REPO is set) ---
if [[ -n "${HF_REPO:-}" ]]; then
    HF_PATH_IN_REPO="${OPP_SUBDIR}/${SAFE_NAME}_${TIMESTAMP}"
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
