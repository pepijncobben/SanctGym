#!/usr/bin/env bash
# Big6 smoke test — ~5 min run to verify the pipeline end-to-end.
#
# Prerequisites (run once per pod):
#   pip uninstall -y transformer-engine megatron-core
#   python3 examples/data_preprocess/big6_dataset.py \
#       --local_save_dir ~/data/big6_smoke \
#       --rows_per_game_train 32 \
#       --rows_per_game_val 12
#   python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"
#
# Usage:
#   bash examples/grpo_trainer/run_qwen3-4b_big6_smoke.sh
#
# Differences from the full run:
#   - Tiny dataset (32 train / 12 val rows) → 1 step total
#   - rollout.n=4 instead of 8
#   - max_response_length=2048 instead of 4096
#   - Checkpointing and validation disabled (save_freq/test_freq=999)

set -x

pip uninstall -y transformer-engine megatron-core 2>/dev/null || true

unset CUDA_VISIBLE_DEVICES

N_GPUS=2
TP_SIZE=2

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
project_name=big6
experiment_name=smoke_${TIMESTAMP}
train_dir=outputs/${project_name}/${experiment_name}
mkdir -p "${train_dir}"

export VERL_FILE_LOGGER_PATH="${train_dir}/metrics.jsonl"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    TRAINER_LOGGER='["console","file","wandb"]'
else
    TRAINER_LOGGER='["console","file"]'
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${HOME}/data/big6_smoke/train.parquet" \
    data.val_files="${HOME}/data/big6_smoke/test.parquet" \
    data.train_batch_size=32 \
    data.max_prompt_length=512 \
    data.max_response_length=2048 \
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
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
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
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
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
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    trainer.save_freq=999 \
    trainer.test_freq=999 \
    trainer.total_epochs=1 \
    2>&1 | tee "${train_dir}/train.log"
