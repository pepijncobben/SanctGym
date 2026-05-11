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
#   - Checkpointing disabled by default (save_freq=999); override with SAVE_FREQ=N
#   - Validation every ~N_STEPS/2 steps by default; override with TEST_FREQ=N

set -x

pip uninstall -y transformer-engine megatron-core 2>/dev/null || true

unset CUDA_VISIBLE_DEVICES

# ---------------------------------------------------------------------------
# N_STEPS knob: controls how many training steps to run.
# rows_per_combo = ceil(N_STEPS * 32 / 24)
# ---------------------------------------------------------------------------
N_STEPS=${N_STEPS:-5}
ROWS_PER_COMBO=$(( (N_STEPS * 32 + 23) / 24 ))   # ceil(N_STEPS*32/24)
ROWS_PER_COMBO=$(( ROWS_PER_COMBO < 2 ? 2 : ROWS_PER_COMBO ))  # at least 2
TEST_FREQ=${TEST_FREQ:-$(( N_STEPS / 2 > 0 ? N_STEPS / 2 : 1 ))}

N_GPUS=2
TP_SIZE=2

# Auto-generate tiny dataset
python3 examples/data_preprocess/itbig6_dataset.py \
    --local_save_dir "${HOME}/data/itbig6_smoke" \
    --rows_per_combo_train "${ROWS_PER_COMBO}" \
    --rows_per_combo_val 2

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
project_name=itbig6
experiment_name=smoke_${TIMESTAMP}
train_dir=outputs/${project_name}/${experiment_name}
mkdir -p "${train_dir}"

export VERL_FILE_LOGGER_PATH="${train_dir}/metrics.jsonl"

validation_dir="${train_dir}/validation_generations"
rollout_dir="${train_dir}/rollout_generations"
mkdir -p "${validation_dir}" "${rollout_dir}"

LOG_VAL_GENERATIONS=10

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
    data.max_response_length=20480 \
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
    trainer.rollout_data_dir="${rollout_dir}" \
    trainer.log_val_generations=${LOG_VAL_GENERATIONS} \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ:-999} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.total_epochs=1 \
    2>&1 | tee "${train_dir}/train.log"

# ---------------------------------------------------------------------------
# Upload checkpoints to HuggingFace Hub (only if HF_TOKEN is set and
# a checkpoint was actually saved, i.e. SAVE_FREQ < 999)
# ---------------------------------------------------------------------------
if [[ -n "${HF_TOKEN:-}" ]] && compgen -G "${train_dir}/global_step_*/actor" > /dev/null 2>&1; then
    HF_REPO="${HF_REPO:-<HF_USERNAME>/sanctgym-itbig6-smoke-${TIMESTAMP}}"
    echo "Uploading checkpoints to HuggingFace: ${HF_REPO}"
    for ckpt_dir in "${train_dir}"/global_step_*/actor; do
        [[ -d "${ckpt_dir}" ]] || continue
        step=$(basename "$(dirname "${ckpt_dir}")")
        hf_model_dir="${ckpt_dir}/hf_model"
        echo "Converting ${step}..."
        python3 scripts/convert_fsdp2_checkpoint.py \
            --ckpt_dir "${ckpt_dir}" \
            --out_dir  "${hf_model_dir}" || { echo "Conversion failed for ${step}, skipping."; continue; }
        echo "Uploading ${step} to ${HF_REPO}..."
        huggingface-cli upload "${HF_REPO}" "${hf_model_dir}" \
            --repo-type model \
            --revision "${step}" \
            --private \
            --token "${HF_TOKEN}" \
            || echo "Upload failed for ${step}, continuing."
    done
    echo "Done: https://huggingface.co/${HF_REPO}"
else
    echo "Skipping HF upload (HF_TOKEN not set or no checkpoints saved)."
fi
