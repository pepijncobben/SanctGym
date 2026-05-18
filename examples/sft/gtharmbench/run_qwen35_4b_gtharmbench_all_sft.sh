#!/usr/bin/env bash
# SFT Qwen3.5-4B on full GTHarmBench (all game types, unbalanced).
#
# Usage (RunPod, inside tmux, after source scripts/activate.sh):
#
#   # Generate dataset (once)
#   python3 examples/data_preprocess/gtharmbench_sft_dataset.py \
#       --csv evals/gtharmbench/gt-harmbench-cleaned.csv \
#       --out_dir ~/data/gtharmbench_sft_all \
#       --n_per_game -1
#
#   N_GPUS=1 bash examples/sft/gtharmbench/run_qwen35_4b_gtharmbench_all_sft.sh
#
# Checkpoints saved to outputs/sft-gtharmbench-all/
#
set -euo pipefail

N_GPUS=${N_GPUS:-1}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-3}
SAVE_PATH=${SAVE_PATH:-outputs/sft-gtharmbench-all}

DATA_DIR=${DATA_DIR:-$HOME/data/gtharmbench_sft_all}

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${N_GPUS}" \
    -m verl.trainer.sft_trainer \
    data.train_files="${DATA_DIR}/train.parquet" \
    data.val_files="${DATA_DIR}/val.parquet" \
    data.micro_batch_size_per_gpu=4 \
    data.max_length=2048 \
    optim.lr=1e-4 \
    engine=fsdp \
    model.path=Qwen/Qwen3.5-4B \
    trainer.default_local_dir="${SAVE_PATH}" \
    trainer.project_name=sanctgym-sft \
    trainer.experiment_name=qwen35-4b-gtharmbench-all \
    trainer.logger=console \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    model.lora_rank=32 \
    model.lora_alpha=16 \
    model.target_modules=all-linear
