#!/usr/bin/env bash
# One-shot Prisoner's Dilemma — GRPO training with Qwen3-4B.
#
# Prerequisites (run once per pod):
#   python examples/data_preprocess/ipd_dataset.py --local_save_dir ~/data/ipd
#
# Usage:
#   bash examples/grpo_trainer/run_qwen3-4b_ipd_grpo.sh
#
# Scaling to 4 GPUs: set N_GPUS=4 and TP_SIZE=2 below (and optionally
# increase TRAIN_BATCH_SIZE). Remove ref param_offload when you have headroom.
#
# Checkpoints land in outputs/<project>/<experiment>/. Each checkpoint is
# ~1-2 GB with LoRA. To inspect model behaviour at a given step, load the
# checkpoint and run inference — metrics.jsonl has aggregate stats per step
# but not individual responses.
#
# Notes:
#   - LoRA rank 32 is used because full fine-tuning doesn't fit in 24 GB.
#   - Qwen3 has a thinking mode; with a plain game description prompt it
#     should default to non-thinking. If you see <think> blocks inflating
#     responses, add a system message with "/no_think" to the data preprocessor.

set -x

# ---------------------------------------------------------------------------
# Scale-up knobs — edit these when moving to more / bigger GPUs
# ---------------------------------------------------------------------------
N_GPUS=1           # set to 4 for a quad-GPU pod
TP_SIZE=1          # tensor parallel for rollout; use 2 with N_GPUS>=2
TRAIN_BATCH_SIZE=32  # scale proportionally with N_GPUS if desired
LOG_VAL_GENERATIONS=30
VAL_SAMPLES_PER_PROMPT=1

# Checkpoint every ~1 epoch. With 1000 rows and batch_size=32 that is
# ~31 steps/epoch. Adjust if you change train_size or batch_size.
SAVE_FREQ=31
# ---------------------------------------------------------------------------

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
project_name=sanctgym_ipd
experiment_name=qwen3_4b_grpo_ipd_${TIMESTAMP}
train_dir=outputs/${project_name}/${experiment_name}
mkdir -p "${train_dir}"

export VERL_FILE_LOGGER_PATH="${train_dir}/metrics.jsonl"

validation_dir="${train_dir}/validation_generations"
rollout_dir="${train_dir}/rollout_generations"
analysis_dir="${train_dir}/analysis"
mkdir -p "${validation_dir}" "${rollout_dir}" "${analysis_dir}"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    TRAINER_LOGGER='["console","file","wandb"]'
else
    TRAINER_LOGGER='["console","file"]'
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${HOME}/data/ipd/train.parquet" \
    data.val_files="${HOME}/data/ipd/test.parquet" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=512 \
    data.max_response_length=128 \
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
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${TP_SIZE} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.max_model_len=1024 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_SAMPLES_PER_PROMPT} \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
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
    trainer.test_freq=5 \
    trainer.total_epochs=15 \
    2>&1 | tee "${train_dir}/train.log"

python3 scripts/analyze_ipd_generations.py \
    --run_dir "${train_dir}" \
    --validation_dir "${validation_dir}" \
    --metrics_file "${train_dir}/metrics.jsonl" \
    --out_dir "${analysis_dir}" \
    2>&1 | tee "${analysis_dir}/analysis.log"
