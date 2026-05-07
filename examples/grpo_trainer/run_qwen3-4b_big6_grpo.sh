#!/usr/bin/env bash
# Big6 — GRPO training with Qwen3-4B across 6 canonical 2×2 games.
#
# Prerequisites (run once per pod):
#   python examples/data_preprocess/big6_dataset.py --local_save_dir ~/data/big6
#
# Usage:
#   bash examples/grpo_trainer/run_qwen3-4b_big6_grpo.sh
#
# GPU config: 2× A100 80GB SXM (actor+ref on GPU 0, vLLM rollout on GPU 1 with TP=2).
# For 1-GPU fallback: set N_GPUS=1, TP_SIZE=1, free_cache_engine=True.
#
# Dataset: 3 000 train rows (500/game × 6 games), shuffled.
# With TRAIN_BATCH_SIZE=32 that is ~94 steps/epoch.
# SAVE_FREQ=32 saves at steps 32, 64, 96, … — hits the ~step-30 convergence point and epoch boundary.
# Set to 94 to save once per epoch instead.

set -x

# ---------------------------------------------------------------------------
# Scale-up knobs
# ---------------------------------------------------------------------------
N_GPUS=2
TP_SIZE=2
TRAIN_BATCH_SIZE=32
LOG_VAL_GENERATIONS=30
VAL_SAMPLES_PER_PROMPT=1

# ~1 epoch with 3 000 train rows and batch_size=32
SAVE_FREQ=32
# ---------------------------------------------------------------------------

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
project_name=big6
experiment_name=qwen3_4b_grpo_big6_${TIMESTAMP}
train_dir=outputs/${project_name}/${experiment_name}
mkdir -p "${train_dir}"

export VERL_FILE_LOGGER_PATH="${train_dir}/metrics.jsonl"

validation_dir="${train_dir}/validation_generations"
rollout_dir="${train_dir}/rollout_generations"
analysis_dir="${train_dir}/analysis"
mkdir -p "${validation_dir}" "${rollout_dir}" "${analysis_dir}"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    TRAINER_LOGGER='["console","file","wandb"]'
    export WANDB_NOTES="Big6 GRPO experiment — 6 canonical 2x2 games (PD, Chicken, Stag Hunt, BoS, Coordination, Harmony). Abstract action tokens, random payoffs per row, no game name in prompt. Model must read the payoff matrix to determine rational action. p_a=0.5 fixed. Key metrics: critic/score/mean (reward), val-aux/big6/rational/mean@1 (rational play rate), val-aux/big6/parsed/mean@1 (parse rate). TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}, N_GPUS=${N_GPUS}, TP_SIZE=${TP_SIZE}, 1 epoch (~94 steps)."
else
    TRAINER_LOGGER='["console","file"]'
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${HOME}/data/big6/train.parquet" \
    data.val_files="${HOME}/data/big6/test.parquet" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=512 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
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
    actor_rollout_ref.rollout.max_model_len=3072 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_SAMPLES_PER_PROMPT} \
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
    trainer.test_freq=10 \
    trainer.total_epochs=1 \
    2>&1 | tee "${train_dir}/train.log"

python3 scripts/report_big6_run.py \
    --run_dir "${train_dir}" \
    2>&1 | tee "${analysis_dir}/analysis.log"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    python3 - <<PYEOF
import wandb

api = wandb.Api()
# Find the training run by name and resume it to attach the artifact
runs = api.runs("${project_name}", filters={"display_name": "${experiment_name}"})
run_id = runs[0].id if runs else None

run = wandb.init(
    project="${project_name}",
    name="${experiment_name}",
    id=run_id,
    resume="must" if run_id else "never",
)
artifact = wandb.Artifact("${experiment_name}-analysis", type="report")
artifact.add_dir("${analysis_dir}")
run.log_artifact(artifact)
wandb.finish()
print(f"W&B artifact uploaded to run {run_id}.")
PYEOF
fi

if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    echo "Training complete. Stopping pod ${RUNPOD_POD_ID}..."
    runpodctl stop pod "${RUNPOD_POD_ID}"
fi
