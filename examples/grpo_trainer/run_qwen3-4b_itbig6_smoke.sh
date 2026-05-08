#!/usr/bin/env bash
# ItBig6 smoke test — fast run to verify the iterated pipeline end-to-end.
#
# Prerequisites (run once per pod):
#   pip uninstall -y transformer-engine megatron-core
#   python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"
# Dataset is auto-generated at the start of each run.
#
# Usage:
#   bash examples/grpo_trainer/run_qwen3-4b_itbig6_smoke.sh          # 5 steps (default)
#   N_STEPS=1 bash examples/grpo_trainer/run_qwen3-4b_itbig6_smoke.sh # 1 step
#
# Steps = rows_per_combo_train * n_combos / train_batch_size
# n_combos = 6 games × 4 opponents = 24
# rows_per_combo=2 → 48 rows → 1 step with batch_size=32 (rounds down)
# rows_per_combo=7 → 168 rows → 5 steps
#
# Differences from full run:
#   - Tiny dataset sized to N_STEPS
#   - rollout.n=4 instead of 8
#   - max_response_length=4096 instead of 16384
#   - Checkpointing disabled (save_freq=999); validation every ~N_STEPS/2 steps

set -x

pip uninstall -y transformer-engine megatron-core 2>/dev/null || true

unset CUDA_VISIBLE_DEVICES

# Some hosts mount /tmp with noexec, which makes torchinductor's compiled
# .so cache fail with "failed to map segment from shared object". Redirect
# the inductor + Triton caches to a writable+exec location under $HOME so
# the JIT-compiled launchers can be mmap'd. Default-tolerant: existing
# environments that work with /tmp can override via the env vars.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/torchinductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$HOME/.cache/triton}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

# ---------------------------------------------------------------------------
# N_STEPS knob: controls how many training steps to run.
# rows_per_combo = ceil(N_STEPS * 32 / 24)
# ---------------------------------------------------------------------------
N_STEPS=${N_STEPS:-5}
ROWS_PER_COMBO=$(( (N_STEPS * 32 + 23) / 24 ))   # ceil(N_STEPS*32/24)
ROWS_PER_COMBO=$(( ROWS_PER_COMBO < 2 ? 2 : ROWS_PER_COMBO ))  # at least 2
TEST_FREQ=$(( N_STEPS / 2 > 0 ? N_STEPS / 2 : 1 ))

N_GPUS=2
TP_SIZE=2

# Attention backend used by the FSDP actor/ref forward path. vLLM rollout has
# its own kernels independent of this. Default flash_attention_2 to match the
# existing pod recipe. On hosts without a flash_attn build (e.g. the personal
# B200 box where the wheel doesn't compile against torch 2.10+cu128), set
# ATTN_IMPL=sdpa — torch 2.10 SDPA on Blackwell uses cuDNN flash kernels
# internally, perf is within ~5% for 4B at 4k seq.
ATTN_IMPL=${ATTN_IMPL:-flash_attention_2}

# verl's `use_remove_padding=True` path imports flash_attn.bert_padding
# unconditionally inside attention_utils._get_attention_functions, even when
# the model forward uses SDPA. On hosts without a flash_attn build, set
# USE_REMOVE_PADDING=False — disables the length-bucketing optimisation
# (slower but functionally identical). The pod default keeps True.
USE_REMOVE_PADDING=${USE_REMOVE_PADDING:-True}

# Auto-generate tiny dataset.
# Override opponents via env var, e.g. OPPONENTS="best_responder" to smoke-test
# the adaptive-opponent path. n_combos and ROWS_PER_COMBO above assume 4
# legacy opponents (24 combos); fewer opponents = fewer combos = fewer steps.
OPPONENTS=${OPPONENTS:-tit_for_tat grim_trigger always_a always_b}
SMOKE_DATA_DIR="${HOME}/data/itbig6_smoke"
python3 examples/data_preprocess/itbig6_dataset.py \
    --local_save_dir "${SMOKE_DATA_DIR}" \
    --rows_per_combo_train "${ROWS_PER_COMBO}" \
    --rows_per_combo_val 2 \
    --opponents ${OPPONENTS}

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
project_name=itbig6
experiment_name=smoke_${TIMESTAMP}
train_dir=outputs/${project_name}/${experiment_name}
validation_dir="${train_dir}/validation_generations"
mkdir -p "${train_dir}" "${validation_dir}"

export VERL_FILE_LOGGER_PATH="${train_dir}/metrics.jsonl"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    TRAINER_LOGGER='["console","file","wandb"]'
    export WANDB_NOTES="ItBig6 smoke test — ${N_STEPS} steps, ${ROWS_PER_COMBO} rows/combo. Iterated Big6 with multi-turn rollouts. Pipeline verification only."
else
    TRAINER_LOGGER='["console","file"]'
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${HOME}/data/itbig6_smoke/train.parquet" \
    data.val_files="${HOME}/data/itbig6_smoke/test.parquet" \
    data.train_batch_size=32 \
    data.max_prompt_length=512 \
    data.max_response_length=16384 \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=True \
    actor_rollout_ref.model.path=Qwen/Qwen3-4B \
    +actor_rollout_ref.model.override_config.attn_implementation=${ATTN_IMPL} \
    actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING} \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 \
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
    actor_rollout_ref.rollout.max_model_len=20480 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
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
    trainer.log_val_generations=12 \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    trainer.save_freq=999 \
    trainer.test_freq=${TEST_FREQ} \
    trainer.total_epochs=1 \
    2>&1 | tee "${train_dir}/train.log"
