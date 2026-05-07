#!/usr/bin/env bash
# Chicken experiment — GRPO training on Chicken only, with p_a in the prompt.
#
# The model is told the opponent's cooperation probability and must compute
# E[A] vs E[B] to find the best response. This tests whether RL can teach
# explicit matrix reasoning rather than surface heuristics.
#
# Prerequisites (run once per pod):
#   python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"
# Dataset is auto-generated at the start of the run.
#
# Usage:
#   source scripts/activate.sh
#   bash examples/grpo_trainer/run_qwen3-4b_chicken_grpo.sh           # full run (40 steps, ~1h)
#   N_STEPS=3 bash examples/grpo_trainer/run_qwen3-4b_chicken_grpo.sh # smoke test (~5 min)
#
# GPU config: 2× A100 80GB SXM (actor+ref on GPU 0, vLLM rollout on GPU 1 with TP=2).

set -x

pip uninstall -y transformer-engine megatron-core 2>/dev/null || true

unset CUDA_VISIBLE_DEVICES

# ---------------------------------------------------------------------------
# Scale knobs
# N_STEPS: total training steps (default 40 = 2 epochs × 20 steps/epoch)
# ---------------------------------------------------------------------------
N_GPUS=2
TP_SIZE=2
TRAIN_BATCH_SIZE=32
N_STEPS=${N_STEPS:-40}
ROWS_TRAIN=$(( N_STEPS / 2 * TRAIN_BATCH_SIZE ))   # 1 epoch worth of rows
ROWS_VAL=$(( ROWS_TRAIN / 4 ))
ROWS_VAL=$(( ROWS_VAL < 16 ? 16 : ROWS_VAL ))      # at least 16 val rows
SAVE_FREQ=${N_STEPS}                                # save once at end
TEST_FREQ=$(( N_STEPS / 2 > 0 ? N_STEPS / 2 : 1 ))
LOG_VAL_GENERATIONS=20
# ---------------------------------------------------------------------------

# Auto-generate dataset
python3 examples/data_preprocess/chicken_dataset.py \
    --local_save_dir "${HOME}/data/chicken" \
    --rows_train "${ROWS_TRAIN}" \
    --rows_val "${ROWS_VAL}"

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
project_name=chicken
experiment_name=qwen3_4b_grpo_chicken_${TIMESTAMP}
train_dir=outputs/${project_name}/${experiment_name}
mkdir -p "${train_dir}"

export VERL_FILE_LOGGER_PATH="${train_dir}/metrics.jsonl"

validation_dir="${train_dir}/validation_generations"
rollout_dir="${train_dir}/rollout_generations"
analysis_dir="${train_dir}/analysis"
mkdir -p "${validation_dir}" "${rollout_dir}" "${analysis_dir}"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    TRAINER_LOGGER='["console","file","wandb"]'
    export WANDB_NOTES="Chicken-only GRPO experiment. p_a is given explicitly in the prompt so the model can compute E[A] vs E[B] directly. Dataset is 50/50 balanced between rational=A and rational=B rows. Key metric: val-aux/chicken/rational_rate/mean@1 (should start ~0.5, climb toward 1.0 if model learns EV computation). N_STEPS=${N_STEPS}, ROWS_TRAIN=${ROWS_TRAIN}, ROWS_VAL=${ROWS_VAL}, epochs=2, batch_size=32."
else
    TRAINER_LOGGER='["console","file"]'
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${HOME}/data/chicken/train.parquet" \
    data.val_files="${HOME}/data/chicken/test.parquet" \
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
    trainer.validation_data_dir="${validation_dir}" \
    trainer.rollout_data_dir="${rollout_dir}" \
    trainer.log_val_generations=${LOG_VAL_GENERATIONS} \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ} \
    trainer.test_freq=${TEST_FREQ} \
    trainer.total_epochs=2 \
    2>&1 | tee "${train_dir}/train.log"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    python3 - <<PYEOF
import wandb

api = wandb.Api()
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

