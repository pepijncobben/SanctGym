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

# ---------------------------------------------------------------------------
# CUDA / Ray initialisation fix (required on CUDA 12.9+ / A100 SXM4 pods)
#
# Ray assigns GPUs by writing CUDA_VISIBLE_DEVICES inside already-running worker
# processes.  On strict CUDA drivers this corrupts an already-initialised CUDA
# context (cudaErrorUnknown).  NOSET=1 tells Ray to skip that write; verl's
# Worker._setup_env_cuda_visible_devices() calls set_device(local_rank) instead,
# which is safe after CUDA is already initialised.
# We pre-set CUDA_VISIBLE_DEVICES here so all workers inherit the full GPU list
# at startup; individual device selection happens inside each worker via set_device.
# ---------------------------------------------------------------------------
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1

# ---------------------------------------------------------------------------
# Scale-up knobs
# ---------------------------------------------------------------------------
N_GPUS=2
TP_SIZE=2
TRAIN_BATCH_SIZE=32
LOG_VAL_GENERATIONS=30
VAL_SAMPLES_PER_PROMPT=1

SAVE_FREQ=32
# ---------------------------------------------------------------------------

# Expose all N_GPUS GPUs to every worker process at startup (NOSET mode: Ray
# does not change this after init; set_device selects per-worker device instead).
export CUDA_VISIBLE_DEVICES=$(python3 -c "print(','.join(map(str, range(${N_GPUS}))))")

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
    trainer.test_freq=10 \
    trainer.total_epochs=1 \
    2>&1 | tee "${train_dir}/train.log"
