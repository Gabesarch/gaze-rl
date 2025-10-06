#!/bin/bash
# Update this file with your environment-specific paths before running scripts in this repo.
# The defaults below match the current cluster layout but should be edited for your account.

# --- Conda environment ---
if [ -f "${CONDA_PROFILE_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" ]; then
  # shellcheck source=/dev/null
  source "${CONDA_PROFILE_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
elif command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  echo "[set_paths] conda initialization script not found. Update set_paths.sh." >&2
fi

if ! conda activate reason-vlm >/dev/null 2>&1; then
  echo "[set_paths] Failed to activate 'reason-vlm' conda environment. Update set_paths.sh." >&2
fi

# --- Project storage roots ---
: "${ROOT_PATH:=/scratch/gpfs/ZHUANGL/gs1693}"
export ROOT_PATH

: "${HF_HOME:=$ROOT_PATH/hf_cache}"
: "${HF_DATASETS_CACHE:=$HF_HOME/datasets}"
: "${TRANSFORMERS_CACHE:=$HF_HOME/transformers}"
: "${VLLM_CACHE_ROOT:=$ROOT_PATH/vllm_cache}"
: "${WANDB_DIR:=$ROOT_PATH}"
: "${TQDM_MININTERVAL:=10}"

export HF_HOME HF_DATASETS_CACHE TRANSFORMERS_CACHE VLLM_CACHE_ROOT WANDB_DIR TQDM_MININTERVAL

: "${WANDB_ENTITY:=your-wandb-entity}"
export WANDB_ENTITY

for dir in "$HF_HOME" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$VLLM_CACHE_ROOT" "$WANDB_DIR"; do
  [ -n "$dir" ] && mkdir -p "$dir"
done
