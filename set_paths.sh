#!/bin/bash
# Update this file with your environment-specific paths before running scripts in this repo.
# The defaults below match the current cluster layout but should be edited for your account.

source ~/miniconda3/etc/profile.d/conda.sh

conda activate reason-vlm-c

export REPO_ROOT="/home/qw3460/qw3460-per/workspace/reason-vlm"
export ROOT_PATH="/home/qw3460/qw3460-per"

export TQDM_MININTERVAL=10

export HF_HOME="$ROOT_PATH/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export VLLM_CACHE_ROOT="$ROOT_PATH/.cache/vllm"

mkdir -p "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$VLLM_CACHE_ROOT"
export WANDB_DIR="$ROOT_PATH"
mkdir -p "$WANDB_DIR"
