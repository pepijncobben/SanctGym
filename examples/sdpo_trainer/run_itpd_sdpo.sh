#!/usr/bin/env bash
# ItPdSdpo — SDPO training on iterated Prisoner's Dilemma.
#
# Trains a model to self-refine iterated-PD play via SDPO (Self-Distillation Policy
# Optimization): each episode is rolled out once, a post-game diagnostic feedback log is built
# from its transcript, and the policy is distilled toward a teacher-forced pass over the SAME
# tokens conditioned on that feedback. Opening rounds (1-2) are masked from the SDPO loss.
#
# Prerequisites (run once per pod):
#   python3 examples/data_preprocess/itpd_sdpo_dataset.py --local_save_dir ~/data/itpd_sdpo
#
# Usage:
#   bash examples/sdpo_trainer/run_itpd_sdpo.sh
#   MODEL_PATH=Qwen/Qwen3-4B bash examples/sdpo_trainer/run_itpd_sdpo.sh   # milestone-1/2 on known-good model
#
# CRITICAL: unlike the itbig6 GRPO script, this uses trainer.use_legacy_worker_impl=enable.
# SDPO colocates the self-teacher (ref module) inside the actor worker via Role.ActorRolloutRef,
# which only exists on the legacy worker path. use_legacy_worker_impl=disable will be rejected
# by the SDPO guardrail in main_ppo.py. Rollout still runs through the agent loop either way.
#
# Cost note: SDPO adds one teacher forward pass per micro-batch (~15-30% over GRPO). There is no
# second generation pass (single-rollout design), so no doubled rollout cost.

set -x

pip uninstall -y transformer-engine megatron-core 2>/dev/null || true

unset CUDA_VISIBLE_DEVICES

# ---------------------------------------------------------------------------
# Scale-up knobs
# ---------------------------------------------------------------------------
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-4B}"
N_GPUS="${N_GPUS:-4}"
TP_SIZE="${TP_SIZE:-2}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
# Sampling. TEMPERATURE/TOP_P control diversity. REPETITION_PENALTY > 1.0 discourages the model
# from looping/repeating itself (Qwen reasoning models tend to ramble "wait... wait..."); 1.05-1.15
# is a good range. 1.0 = disabled.
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
ROLLOUT_N="${ROLLOUT_N:-8}"      # rollouts per prompt; shrink for fast smoke tests
N_STEPS="${N_STEPS:-}"           # if set, caps total_training_steps (smoke tests)
LOG_VAL_GENERATIONS="${LOG_VAL_GENERATIONS:-30}"
VAL_SAMPLES_PER_PROMPT="${VAL_SAMPLES_PER_PROMPT:-1}"
SAVE_FREQ="${SAVE_FREQ:-50}"
TEST_FREQ="${TEST_FREQ:-10}"
# Episode-length / dataset knobs (shrink episodes for faster smoke rollout)
DELTA="${DELTA:-0.8}"            # per-round continuation probability (lower = shorter episodes)
# Opening rounds masked out of the SDPO loss (opponent not yet behaviorally identifiable). Higher
# = safer (less hindsight leak) but fewer episodes contribute (short episodes become fully masked).
# 1 roughly doubles usable episodes vs 2, at a small purity cost. Lower this if
# self_distillation/fully_masked_episode_fraction is high and sdpo_eligible is low.
MASKED_OPENING_ROUNDS="${MASKED_OPENING_ROUNDS:-2}"
# Tier-2 feedback: append a plain-words description of the opponent's realized response
# pattern to the post-game log (teaching signal for the teacher). Set False for the Tier-1
# diagnostic payoff table only. Pure Tier-1 gives the teacher nothing to distill when the
# student's own trajectory was poor, so this defaults on.
FEEDBACK_TIER2="${FEEDBACK_TIER2:-True}"
MAX_ROUNDS="${MAX_ROUNDS:-20}"   # hard cap on rounds per episode
ROWS_PER_OPPONENT_TRAIN="${ROWS_PER_OPPONENT_TRAIN:-200}"
ROWS_PER_OPPONENT_VAL="${ROWS_PER_OPPONENT_VAL:-40}"
# Max tokens generated per assistant turn. The dominant rollout cost is long chain-of-thought
# per move; lowering this (e.g. 1024) hard-caps reasoning length for a much faster smoke test.
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-20480}"
# Thinking mode. With ENABLE_THINKING=True the model emits a <think> block before its move —
# but Qwen3-4B rambles/loops for thousands of tokens and gets truncated before emitting a move
# (unparseable). ENABLE_THINKING=False (no-think) makes it output the move directly: clean parse,
# short responses, no truncation. This is what the itall144 experiments use. STRONGLY recommended
# False for this task; pair with a modest MAX_RESPONSE_LENGTH (e.g. 2048).
ENABLE_THINKING="${ENABLE_THINKING:-True}"
# vLLM CUDA-graph capture crashes during warmup for Qwen3.5's hybrid/multimodal LoRA path;
# set ENFORCE_EAGER=True to skip cudagraph capture (slower rollout, but works). Needed for
# Qwen3.5-4B; leave false for dense models like Qwen3-4B.
ENFORCE_EAGER="${ENFORCE_EAGER:-False}"
# Remove-padding packs variable-length sequences without pad tokens (faster). Qwen3.5's Gated
# DeltaNet torch-fallback kernel may not handle the packed layout (illegal memory access in
# torch_chunk_gated_delta_rule); set USE_REMOVE_PADDING=False to feed standard padded batches.
USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-True}"
# Gradient checkpointing trades compute for memory; also implicated in the DeltaNet crash stack.
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-True}"
# LoRA rank: 0 = full fine-tuning (default). LoRA on multimodal Qwen3.5 hits vLLM
# weight-loading bugs (base_layer names on the vision tower), so full-FT is the reliable path
# there. Set LORA_RANK=32 for LoRA on dense models like Qwen3-4B if you want it.
LORA_RANK="${LORA_RANK:-0}"
LORA_ALPHA="${LORA_ALPHA:-64}"
# Memory: full fine-tuning (LORA_RANK=0) + SDPO's colocated teacher + full-vocab teacher
# logits is memory-hungry. Set PARAM_OFFLOAD/OPTIMIZER_OFFLOAD=True to offload params/optimizer
# to CPU RAM (slower, but avoids CUDA OOM on the teacher forward pass). GPU_MEM_UTIL lowers
# vLLM's share to free GPU memory for training.
PARAM_OFFLOAD="${PARAM_OFFLOAD:-False}"
OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-False}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.7}"
# Max tokens per micro-batch forward. This directly sizes the teacher's full-vocab logits
# tensor (tokens x vocab), which is the OOM culprit for large-vocab models like Qwen3.5 with
# full_logit_distillation. Lower it (e.g. 8192) to shrink that tensor. Must be >= the longest
# sequence (prompt+response); for long-episode real runs it needs to be large (~28672), so
# real runs need more GPUs or must accept the memory cost.
MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-28672}"
# SDPO distillation flavor. full_logit_distillation=True materializes the full-vocab teacher
# logits (dense JSD signal, ALPHA=0.5) — but that tensor is the OOM culprit on long episodes.
# Set FULL_LOGIT_DISTILLATION=False for the token-level reverse-KL path (no full-vocab tensor,
# far less memory); that path REQUIRES ALPHA=1.0 (asserted in core_algos). So to go light on
# memory: FULL_LOGIT_DISTILLATION=False ALPHA=1.0.
FULL_LOGIT_DISTILLATION="${FULL_LOGIT_DISTILLATION:-True}"
ALPHA="${ALPHA:-0.5}"
# ---------------------------------------------------------------------------

# Auto-generate dataset (4 opponents: tit_for_tat, grim_trigger, pavlov, tit_for_two_tats)
python3 examples/data_preprocess/itpd_sdpo_dataset.py \
    --local_save_dir "${HOME}/data/itpd_sdpo" \
    --rows_per_opponent_train "${ROWS_PER_OPPONENT_TRAIN}" \
    --rows_per_opponent_val "${ROWS_PER_OPPONENT_VAL}" \
    --delta "${DELTA}" \
    --max_rounds "${MAX_ROUNDS}"

TIMESTAMP=$(date +%Y%m%d.%H%M%S)
project_name=itpd_sdpo
model_tag=$(basename "${MODEL_PATH}" | tr '[:upper:]' '[:lower:]' | tr '.' '_' | tr '/' '_')
experiment_name=${model_tag}_sdpo_itpd_${TIMESTAMP}
train_dir=outputs/${project_name}/${experiment_name}
mkdir -p "${train_dir}"

export VERL_FILE_LOGGER_PATH="${train_dir}/metrics.jsonl"

validation_dir="${train_dir}/validation_generations"
rollout_dir="${train_dir}/rollout_generations"
mkdir -p "${validation_dir}" "${rollout_dir}"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    TRAINER_LOGGER='["console","file","wandb"]'
    export WANDB_NOTES="[PARAMS] model=${MODEL_PATH} | gpus=${N_GPUS} tp=${TP_SIZE} | lora_rank=${LORA_RANK} lora_alpha=${LORA_ALPHA} | \
enable_thinking=${ENABLE_THINKING} | temp=${TEMPERATURE} top_p=${TOP_P} rep_penalty=${REPETITION_PENALTY} | \
max_response_len=${MAX_RESPONSE_LENGTH} max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU} | \
full_logit_distill=${FULL_LOGIT_DISTILLATION} alpha=${ALPHA} | \
train_batch=${TRAIN_BATCH_SIZE} rollout_n=${ROLLOUT_N} n_steps=${N_STEPS:-full-epoch} | \
delta=${DELTA} max_rounds=${MAX_ROUNDS} mask_rounds=${MASKED_OPENING_ROUNDS} tier2=${FEEDBACK_TIER2} rows/opp=${ROWS_PER_OPPONENT_TRAIN} | \
enforce_eager=${ENFORCE_EAGER} remove_padding=${USE_REMOVE_PADDING} grad_ckpt=${GRADIENT_CHECKPOINTING} | \
param_offload=${PARAM_OFFLOAD} optim_offload=${OPTIMIZER_OFFLOAD} gpu_mem_util=${GPU_MEM_UTIL}
[DESC] SDPO on iterated PD. Opponents: tit_for_tat, grim_trigger, pavlov, tit_for_two_tats. Single-rollout self-refinement: per-episode post-game feedback log, teacher-forced distillation over the same tokens, opening rounds 1-2 masked. Watch: critic/score/mean, self_distillation/{masked_token_fraction,fully_masked_episode_fraction}, val-aux/itpd_sdpo/{parsed,sdpo_eligible}, actor/grad_norm."
else
    TRAINER_LOGGER='["console","file"]'
fi

# Optional total-steps cap for smoke tests
STEPS_ARG=()
if [[ -n "${N_STEPS}" ]]; then
    STEPS_ARG=(trainer.total_training_steps="${N_STEPS}")
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=False \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=2.0 \
    data.train_files="${HOME}/data/itpd_sdpo/train.parquet" \
    data.val_files="${HOME}/data/itpd_sdpo/test.parquet" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=512 \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    data.truncation='right' \
    data.shuffle=True \
    +data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING} \
    actor_rollout_ref.model.enable_gradient_checkpointing=${GRADIENT_CHECKPOINTING} \
    actor_rollout_ref.model.lora_rank=${LORA_RANK} \
    actor_rollout_ref.model.lora_alpha=${LORA_ALPHA} \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.actor.policy_loss.loss_mode=sdpo \
    actor_rollout_ref.actor.self_distillation.full_logit_distillation=${FULL_LOGIT_DISTILLATION} \
    actor_rollout_ref.actor.self_distillation.distillation_topk=100 \
    actor_rollout_ref.actor.self_distillation.alpha=${ALPHA} \
    actor_rollout_ref.actor.self_distillation.teacher_regularization=ema \
    actor_rollout_ref.actor.self_distillation.teacher_update_rate=0.05 \
    actor_rollout_ref.actor.self_distillation.is_clip=2.0 \
    actor_rollout_ref.actor.self_distillation.masked_opening_rounds=${MASKED_OPENING_ROUNDS} \
    actor_rollout_ref.actor.self_distillation.feedback_tier2=${FEEDBACK_TIER2} \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=${PARAM_OFFLOAD} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPTIMIZER_OFFLOAD} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${TP_SIZE} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.max_model_len=20480 \
    actor_rollout_ref.rollout.enforce_eager=${ENFORCE_EAGER} \
    actor_rollout_ref.rollout.temperature=${TEMPERATURE} \
    actor_rollout_ref.rollout.top_p=${TOP_P} \
    +actor_rollout_ref.rollout.repetition_penalty=${REPETITION_PENALTY} \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.n=${VAL_SAMPLES_PER_PROMPT} \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=20 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=20 \
    actor_rollout_ref.rollout.multi_turn.interaction_config_path=examples/sdpo_trainer/config/itpd_sdpo_interaction.yaml \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=${PARAM_OFFLOAD} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    trainer.use_legacy_worker_impl=enable \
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
    "${STEPS_ARG[@]}" \
    2>&1 | tee "${train_dir}/train.log"
