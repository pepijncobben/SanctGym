#!/usr/bin/env bash
# ItBig6 — GRPO training with Qwen3-4B across 6 canonical 2×2 games (iterated play).
#
# Prerequisites (run once per pod):
#   python examples/data_preprocess/itbig6_dataset.py --local_save_dir ~/data/itbig6
#
# Usage:
#   bash examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh
#
# GPU config: 2× A100 80GB SXM (actor+ref on GPU 0, vLLM rollout on GPU 1 with TP=2).
# For 1-GPU fallback: set N_GPUS=1, TP_SIZE=1, ref param_offload=True.
#
# Dataset: 4 800 train rows (200/combo × 24 combos), shuffled.
# With TRAIN_BATCH_SIZE=32 that is ~150 steps/epoch.
# SAVE_FREQ=32 saves at steps 32, 64, 96, … — captures early convergence and epoch boundary.

set -x

pip uninstall -y transformer-engine megatron-core 2>/dev/null || true

unset CUDA_VISIBLE_DEVICES

# ---------------------------------------------------------------------------
# Scale-up knobs
# ---------------------------------------------------------------------------
N_GPUS=4
TP_SIZE=2
TRAIN_BATCH_SIZE=32
LOG_VAL_GENERATIONS=30
VAL_SAMPLES_PER_PROMPT=1

# Dataset: 4 800 train rows (200/combo × 24 combos) → ~150 steps/epoch
# SAVE_FREQ=150: save once at the end (step ~150). Step 1 is saved automatically
# by verl as the initial checkpoint — gives us before/after snapshots on HF.
SAVE_FREQ=150
TEST_FREQ=10
# ---------------------------------------------------------------------------

# Auto-generate dataset
python3 examples/data_preprocess/itbig6_dataset.py \
    --local_save_dir "${HOME}/data/itbig6" \
    --rows_per_combo_train 200 \
    --rows_per_combo_val 20

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
project_name=itbig6
experiment_name=qwen3_4b_grpo_itbig6_${TIMESTAMP}
train_dir=outputs/${project_name}/${experiment_name}
mkdir -p "${train_dir}"

export VERL_FILE_LOGGER_PATH="${train_dir}/metrics.jsonl"

validation_dir="${train_dir}/validation_generations"
rollout_dir="${train_dir}/rollout_generations"
analysis_dir="${train_dir}/analysis"
mkdir -p "${validation_dir}" "${rollout_dir}" "${analysis_dir}"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    TRAINER_LOGGER='["console","file","wandb"]'
    export WANDB_NOTES="ItBig6 GRPO experiment — 6 canonical 2×2 games (PD, Chicken, Stag Hunt, BoS, Coordination, Harmony) with iterated multi-turn rollouts. Opponent strategies: tit_for_tat, grim_trigger, always_a, always_b (24 combos total). Abstract action tokens, random payoffs per row. Model plays up to 20 turns vs frozen opponent strategy per episode. Dataset: 4800 train rows (200/combo), 480 val rows (20/combo). Key metrics: critic/score/mean (reward), val-aux/itbig6/rational/mean@1 (rational play rate), val-aux/itbig6/parsed/mean@1 (parse rate). TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}, N_GPUS=${N_GPUS}, TP_SIZE=${TP_SIZE}, 1 epoch (~150 steps), SAVE_FREQ=${SAVE_FREQ}."
else
    TRAINER_LOGGER='["console","file"]'
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${HOME}/data/itbig6/train.parquet" \
    data.val_files="${HOME}/data/itbig6/test.parquet" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=512 \
    data.max_response_length=16384 \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    data.truncation='right' \
    data.shuffle=True \
    actor_rollout_ref.model.path=Qwen/Qwen3-4B \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${TP_SIZE} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.max_model_len=20480 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_SAMPLES_PER_PROMPT} \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=20 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=20 \
    actor_rollout_ref.rollout.multi_turn.interaction_config_path=examples/grpo_trainer/config/itbig6_interaction.yaml \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    trainer.use_legacy_worker_impl=disable \
    trainer.critic_warmup=0 \
    trainer.logger="${TRAINER_LOGGER}" \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${experiment_name}" \
    trainer.default_local_dir="${train_dir}" \
    trainer.validation_data_dir="${validation_dir}" \
    trainer.rollout_data_dir="${rollout_dir}" \
    trainer.log_val_generations=${LOG_VAL_GENERATIONS} \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.total_epochs=1 \
    2>&1 | tee "${train_dir}/train.log"

# ---------------------------------------------------------------------------
# Upload checkpoints to HuggingFace Hub
# Runs after training; uploads each saved checkpoint as a separate revision.
# Requires: HF_TOKEN env var (or huggingface-cli login done already).
# Set HF_REPO to override the default repo name.
# ---------------------------------------------------------------------------
if [[ -n "${HF_TOKEN:-}" || -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    HF_REPO="${HF_REPO:-<HF_USERNAME>/sanctgym-itbig6-${TIMESTAMP}}"
    echo "Uploading checkpoints to HuggingFace: ${HF_REPO}"

    # Convert and upload each actor checkpoint
    for ckpt_dir in "${train_dir}"/global_step_*/actor; do
        [[ -d "${ckpt_dir}" ]] || continue
        step=$(basename "$(dirname "${ckpt_dir}")")   # e.g. global_step_32
        hf_model_dir="${ckpt_dir}/hf_model"

        echo "Converting ${step}..."
        python3 scripts/convert_fsdp2_checkpoint.py \
            --ckpt_dir "${ckpt_dir}" \
            --out_dir  "${hf_model_dir}" || { echo "Conversion failed for ${step}, skipping."; continue; }

        echo "Uploading ${step} to ${HF_REPO} (revision ${step})..."
        huggingface-cli upload "${HF_REPO}" "${hf_model_dir}" \
            --repo-type model \
            --revision "${step}" \
            --private \
            --exclude "*.gguf" \
            --token "${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN}}" \
            || echo "Upload failed for ${step}, continuing."
    done

    echo "All checkpoints uploaded to https://huggingface.co/${HF_REPO}"
else
    echo "HF_TOKEN not set — skipping HuggingFace checkpoint uploads."
    echo "To enable: export HF_TOKEN=<your_token> before running this script."
fi

if [[ -n "${STOP_POD:-}" && -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "Training complete. Stopping pod ${RUNPOD_POD_ID}..."
    runpodctl stop pod "${RUNPOD_POD_ID}"
fi
