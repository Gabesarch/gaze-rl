#!/bin/bash
#SBATCH --job-name=6domains_verl_grpo_qwen3vl_mix_all
#SBATCH --partition=pli-c
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=968G
#SBATCH --time=24:00:00
#SBATCH --array=1-3%1
#SBATCH --output=slurm/output/%x_%A_%a.log
#SBATCH --error=slurm/error/%x_%A_%a.log

##SBATCH --job-name=verl_grpo_qwen2_5
##SBATCH --nodes=1
##SBATCH --mem=1000G
##SBATCH --cpus-per-task=32
##SBATCH --gres=gpu:8
##SBATCH --time=72:00:00
##SBATCH --partition=ailab
##SBATCH --output=slurm/output/output_%j.log
##SBATCH --error=slurm/error/error_%j.log

set -x
set -o pipefail

ENGINE="${1:-vllm}"
if [ "$#" -gt 0 ]; then
  shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

NUM_GPUS=$SLURM_GPUS_ON_NODE # number of gpus on node
TRAINER_EXPERIMENT_SUFFIX="molmo2_o_7b_instruct_mix_all_v3_6domains"
TRAIN_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/combined_datasets_v3/Qwen3VL_filters_combined_csg_kr_spatial_chart_stem_v3.verl.jsonl"
VAL_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/combined_datasets_v3/Qwen3VL_filters_combined_csg_kr_spatial_chart_stem_v3_val_2k.verl.jsonl"
FORMAT_SCORE=0.2
FILTER_OVERLONG_PROMPTS=False
DTYPE="bfloat16"


# shellcheck source=/dev/null
source "${SCRIPT_DIR}/../../set_paths.sh"

cd "$REPO_ROOT/reason-vlm-rl"

export REPO_ROOT
export ROOT_PATH

DATE_TIME="$(date +%Y%m%d_%H%M%S)"
ALGORITHM_TAG="${ALGORITHM_TAG:-GSPO_fp16_math_verify}"
TRAINER_EXPERIMENT_NAME="${TRAINER_EXPERIMENT_NAME:-${ALGORITHM_TAG}_${TRAINER_EXPERIMENT_SUFFIX}_${DATE_TIME}}"

REWARD_FN_PATH="$REPO_ROOT/reason-vlm-rl/verl/utils/reward_score/math_verify_reward_type_boxed.py"
IMAGE_ROOT="$ROOT_PATH/reason_vlm_datasets"
SYSTEM_PROMPT="$REPO_ROOT/reason-vlm-rl/examples/prompts/system_prompt_chatting.txt"
MODEL_PATH="$HF_HOME/allenai/Molmo2-O-7B"

TRAINER_PROJECT_NAME="verl"
DEFAULT_LOCAL_DIR="$ROOT_PATH/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}"

START_VLLM_JUDGE_SERVER="1"
VLLM_JUDGE_PORT="51001"
VLLM_JUDGE_API_KEY="qwen"
VLLM_JUDGE_MODEL_PATH="$HF_HOME/Qwen/Qwen3-32B"
VLLM_JUDGE_MODEL_NAME="qwen_vllm"
VLLM_JUDGE_CHAT_TEMPLATE="$HF_HOME/Qwen/Qwen3-32B/qwen3_nonthinking.jinja"
VLLM_JUDGE_BASE_URL="http://localhost:${VLLM_JUDGE_PORT}/v1"

JUDGE_PROMPT_PATH="$REPO_ROOT/reason-vlm-rl/examples/prompts/llm_judge_reference.txt"
JUDGE_DEBUG_OUTPUT_DIR="$DEFAULT_LOCAL_DIR/llm_judge_debug"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

for dir in "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$VLLM_CACHE_ROOT"; do
  [ -n "$dir" ] && mkdir -p "$dir"
done

module load proxy/default

LOCAL_NO_PROXY="localhost,127.0.0.1,::1"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}${LOCAL_NO_PROXY}"
export no_proxy="${no_proxy:+${no_proxy},}${LOCAL_NO_PROXY}"

[ -n "$WANDB_DIR" ] && mkdir -p "$WANDB_DIR"

if [ "$NUM_GPUS" -eq 4 ]; then
  GPU_MEMORY_UTILIZATION_LLM_JUDGE=0.3
elif [ "$NUM_GPUS" -eq 8 ]; then
  GPU_MEMORY_UTILIZATION_LLM_JUDGE=0.2
else
  echo "Error: unsupported NUM_GPUS ${NUM_GPUS} for LLM judge server"
  exit 1
fi

cleanup_vllm_server() {
  echo "[INFO] Cleaning up resources..."
  if pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo "[INFO] Killing vLLM server process..."
    pkill -f "vllm serve"
  fi
}
trap cleanup_vllm_server EXIT INT TERM

if [ "$START_VLLM_JUDGE_SERVER" -eq 1 ]; then
  VLLM_JUDGE_LOG_DIR="${VLLM_JUDGE_LOG_DIR:-$ROOT_PATH/vllm_logs}"
  mkdir -p "$VLLM_JUDGE_LOG_DIR"
  echo "Starting vLLM judge server at port ${VLLM_JUDGE_PORT}"

  VLLM_SERVER_DEV_MODE=1 vllm serve "$VLLM_JUDGE_MODEL_PATH" \
    --port "$VLLM_JUDGE_PORT" \
    --served-model-name "$VLLM_JUDGE_MODEL_NAME" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION_LLM_JUDGE" \
    --tensor-parallel-size "$NUM_GPUS" \
    --uvicorn-log-level info \
    --max-model-len 32768 \
    --enable-sleep-mode \
    --chat-template "$VLLM_JUDGE_CHAT_TEMPLATE" \
    --api-key "$VLLM_JUDGE_API_KEY" > "${VLLM_JUDGE_LOG_DIR}/vllm_judge_${VLLM_JUDGE_PORT}_$(date '+%Y-%m-%d_%H-%M-%S').txt" 2>&1 &

  echo "Waiting for vLLM judge server to be ready..."
  VLLM_READY=0
  for i in $(seq 1 90); do
    if curl --noproxy "*" -fsS \
      -H "Authorization: Bearer ${VLLM_JUDGE_API_KEY}" \
      "http://127.0.0.1:${VLLM_JUDGE_PORT}/v1/models" >/dev/null; then
      VLLM_READY=1
      echo "vLLM judge server is ready."
      break
    fi
    sleep 10
  done

  if [ "$VLLM_READY" -ne 1 ]; then
    echo "Error: vLLM judge server did not become ready on port ${VLLM_JUDGE_PORT}"
    exit 1
  fi

  curl --noproxy "*" -fsS -X POST \
    -H "Authorization: Bearer ${VLLM_JUDGE_API_KEY}" \
    "http://127.0.0.1:${VLLM_JUDGE_PORT}/sleep?level=1" >/dev/null

  echo "Waiting for vLLM judge server to enter sleep..."
  SLEEP_READY=0
  for i in $(seq 1 60); do
    status=$(curl --noproxy "*" -fsS \
      -H "Authorization: Bearer ${VLLM_JUDGE_API_KEY}" \
      "http://127.0.0.1:${VLLM_JUDGE_PORT}/is_sleeping" | tr -d '[:space:]')
    if echo "$status" | grep -Eq '(^true$|"sleeping":true|"is_sleeping":true)'; then
      SLEEP_READY=1
      echo "vLLM judge server is sleeping."
      break
    fi
    sleep 1
  done

  if [ "$SLEEP_READY" -ne 1 ]; then
    echo "Warning: timed out waiting for vLLM judge server sleep state; last status: ${status}"
  fi
fi

export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_DISABLE=0
export NCCL_P2P_LEVEL=NVL
export NCCL_IB_DISABLE=1
export NCCL_NVLS_ENABLE=0

if command -v squeue >/dev/null 2>&1; then
  timeout 10s squeue -u "${SLURM_JOB_USER:-$USER}" || true
fi

if [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
  END_TIME=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*EndTime=\([^ ]*\).*/\1/p')
  if [ -n "$END_TIME" ] && [ "$END_TIME" != "Unknown" ]; then
    export MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP
    MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP=$(date -d "$END_TIME" +%s)
  fi
fi

python3 -m verl.trainer.main_ppo \
  --config-path="${SCRIPT_DIR}/config" \
  --config-name='gspo_llmjudge_shared' \
  data.train_files="$TRAIN_FILES" \
  data.val_files="$VAL_FILES" \
  data.filter_overlong_prompts_workers="${SLURM_CPUS_ON_NODE:-64}" \
  data.filter_overlong_prompts="$FILTER_OVERLONG_PROMPTS" \
  data.image_root="$IMAGE_ROOT" \
  data.trust_remote_code=True \
  data.system_prompt="$SYSTEM_PROMPT" \
  actor_rollout_ref.actor.dtype=$DTYPE \
  actor_rollout_ref.rollout.dtype=$DTYPE \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.rollout.name="$ENGINE" \
  actor_rollout_ref.model.trust_remote_code=True \
  trainer.project_name="$TRAINER_PROJECT_NAME" \
  trainer.experiment_name="$TRAINER_EXPERIMENT_NAME" \
  trainer.n_gpus_per_node="$NUM_GPUS" \
  trainer.default_local_dir="$DEFAULT_LOCAL_DIR" \
  trainer.validation_data_dir="$DEFAULT_LOCAL_DIR/validation_data" \
  custom_reward_function.path="$REWARD_FN_PATH" \
  +reward_model.reward_kwargs.format_score="$FORMAT_SCORE" \
  +custom_reward_function.reward_kwargs.format_score="$FORMAT_SCORE" \
  +reward_model.reward_kwargs.llm_judge_kwargs.base_url="$VLLM_JUDGE_BASE_URL" \
  +reward_model.reward_kwargs.llm_judge_kwargs.api_key="$VLLM_JUDGE_API_KEY" \
  +reward_model.reward_kwargs.llm_judge_kwargs.model_name="$VLLM_JUDGE_MODEL_NAME" \
  +reward_model.reward_kwargs.llm_judge_kwargs.port="$VLLM_JUDGE_PORT" \
  +reward_model.reward_kwargs.llm_judge_kwargs.prompt_path="$JUDGE_PROMPT_PATH" \
  +reward_model.reward_kwargs.llm_judge_kwargs.debug_output_dir="$JUDGE_DEBUG_OUTPUT_DIR"