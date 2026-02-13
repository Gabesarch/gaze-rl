#!/bin/bash
#SBATCH --job-name=6domains_molmo2_verl_grpo_mix_all
#SBATCH --partition=pli-c
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=968G
#SBATCH --time=24:00:00
#SBATCH --array=1-30%1
#SBATCH --output=slurm/output/%x_%A_%a.log
#SBATCH --error=slurm/error/%x_%A_%a.log

set -x
set -o pipefail

ENGINE="${1:-vllm}"
if [ "$#" -gt 0 ]; then
  shift
fi

# DATE_TIME="$(date +%Y%m%d_%H%M%S)"
DATE_TIME="20260208_155518"

# MODEL_PATH="$HF_HOME/allenai/Molmo2-8B" # @Qunzhong: can we use allenai/Molmo2-O-7B?
# MODEL_PATH="$HF_HOME/allenai/Molmo2-O-7B" # @Qunzhong: can we use allenai/Molmo2-O-7B? YES
MODEL_PATH="$HF_HOME/qunwang13/molmo2-o-7b"

NUM_GPUS=$SLURM_GPUS_ON_NODE # number of gpus on node
TRAINER_EXPERIMENT_SUFFIX="molmo2_7b_o_mix_all_v3_6domains"
TRAIN_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/combined_datasets_v3/Qwen3VL_filters_combined_csg_kr_spatial_chart_stem_v3.verl.jsonl"
VAL_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/combined_datasets_v3/Qwen3VL_filters_combined_csg_kr_spatial_chart_stem_v3_val_2k.verl.jsonl"
FORMAT_SCORE=0.2
FILTER_OVERLONG_PROMPTS=False
MAX_PIXELS=$((3072 * 3072))
MAX_PROMPT_LENGTH=14336
MAX_RESPONSE_LENGTH=14336
MAX_TOKENS_DYNAMIC_BSZ=$(($MAX_PROMPT_LENGTH + $MAX_RESPONSE_LENGTH))
ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
ACTOR_ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
ACTOR_REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
CRITIC_PPO_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
CRITIC_FORWARD_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
REWARD_FORWARD_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
MAX_NUM_BATCHED_TOKENS=$MAX_TOKENS_DYNAMIC_BSZ
TRAINER_TOTAL_STEPS=4000 # set to none if want to derive from epochs
TRAINER_TOTAL_EPOCHS=20
ULYSSES_SEQUENCE_PARALLEL_SIZE=1 # must divide NUM_GPUS; 1 disables SP
DTYPE="bfloat16"
ACTOR_USE_REMOVE_PADDING=True
VAL_BEFORE_TRAIN=True
FSDP_STRATEGY="fsdp2"
NORMALIZE_BOX_TO_1000=True
ACTOR_USE_FSDP_OFFLOAD=True
# export WANDB_MODE=offline

# shellcheck source=/dev/null
source "./set_paths_updated.sh"

cd "$RL_CODE_PATH"

export REPO_ROOT
export ROOT_PATH

ALGORITHM_TAG="${ALGORITHM_TAG:-GSPO_fp16_math_verify}"
TRAINER_EXPERIMENT_NAME="${TRAINER_EXPERIMENT_NAME:-${ALGORITHM_TAG}_${TRAINER_EXPERIMENT_SUFFIX}_${DATE_TIME}}"

# REWARD_FN_PATH="$RL_CODE_PATH/verl/utils/reward_score/math_verify_reward_type_boxed.py"
REWARD_FN_PATH="$RL_CODE_PATH/verl/utils/reward_score/math_verify_reward_type_boxed_strict.py"
IMAGE_ROOT="$ROOT_PATH/reason_vlm_datasets"
SYSTEM_PROMPT="$RL_CODE_PATH/examples/prompts/system_prompt_chatting.txt"

TRAINER_PROJECT_NAME="verl"
DEFAULT_LOCAL_DIR="$ROOT_PATH/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}"

START_VLLM_JUDGE_SERVER="1"
VLLM_JUDGE_PORT="51001"
VLLM_JUDGE_API_KEY="qwen"
VLLM_JUDGE_MODEL_PATH="$HF_HOME/Qwen/Qwen3-32B"
VLLM_JUDGE_MODEL_NAME="qwen_vllm"
VLLM_JUDGE_CHAT_TEMPLATE="$HF_HOME/Qwen/Qwen3-32B/qwen3_nonthinking.jinja"
VLLM_JUDGE_BASE_URL="http://localhost:${VLLM_JUDGE_PORT}/v1"

JUDGE_PROMPT_PATH="$RL_CODE_PATH/examples/prompts/llm_judge_reference.txt"
JUDGE_DEBUG_OUTPUT_DIR="$DEFAULT_LOCAL_DIR/llm_judge_debug"

# export VLLM_JUDGE_GPU_MEMORY_UTILIZATION=0.3
# export VLLM_JUDGE_MAX_MODEL_LEN=32768
# export VLLM_JUDGE_MAX_NUM_SEQS=32
# export VLLM_JUDGE_MAX_NUM_BATCHED_TOKENS=32768
# export VLLM_JUDGE_ENABLE_PREFIX_CACHING=false
# export VLLM_JUDGE_ENABLE_CHUNKED_PREFILL=false
# export VLLM_JUDGE_FLASHINFER_WORKSPACE_BUFFER_SIZE=134217728
export VLLM_JUDGE_SLEEP_LEVEL=1
JUDGE_TIMEOUT=300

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

# shellcheck source=/dev/null
source "$RL_CODE_PATH/examples/model_runs/shared/llm_judge_server.sh"
llm_judge_setup_and_start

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
  --config-path="$RL_CODE_PATH/examples/model_runs/config" \
  --config-name='gspo_llmjudge_shared' \
  data.train_files="$TRAIN_FILES" \
  data.val_files="$VAL_FILES" \
  data.filter_overlong_prompts_workers="${SLURM_CPUS_ON_NODE:-64}" \
  data.image_root="$IMAGE_ROOT" \
  data.system_prompt="$SYSTEM_PROMPT" \
  data.max_pixels=$MAX_PIXELS \
  data.trust_remote_code=True \
  data.normalize_bbox_to_1000="$NORMALIZE_BOX_TO_1000" \
  actor_rollout_ref.model.trust_remote_code=True \
  data.filter_overlong_prompts="$FILTER_OVERLONG_PROMPTS" \
  actor_rollout_ref.model.path="$MODEL_PATH" \
  actor_rollout_ref.rollout.name="$ENGINE" \
  actor_rollout_ref.actor.dtype=$DTYPE \
  actor_rollout_ref.rollout.dtype=$DTYPE \
  actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS \
  actor_rollout_ref.model.use_remove_padding=$ACTOR_USE_REMOVE_PADDING \
  actor_rollout_ref.actor.strategy="$FSDP_STRATEGY" \
  actor_rollout_ref.actor.fsdp_config.model_dtype=$DTYPE \
  actor_rollout_ref.ref.fsdp_config.model_dtype=$DTYPE \
  actor_rollout_ref.actor.fsdp_config.param_offload=$ACTOR_USE_FSDP_OFFLOAD \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=$ACTOR_USE_FSDP_OFFLOAD \
  trainer.project_name="$TRAINER_PROJECT_NAME" \
  trainer.experiment_name="$TRAINER_EXPERIMENT_NAME" \
  trainer.n_gpus_per_node="$NUM_GPUS" \
  trainer.default_local_dir="$DEFAULT_LOCAL_DIR" \
  trainer.validation_data_dir="$DEFAULT_LOCAL_DIR/validation_data" \
  trainer.val_before_train=$VAL_BEFORE_TRAIN \
  custom_reward_function.path="$REWARD_FN_PATH" \
  +reward_model.reward_kwargs.format_score="$FORMAT_SCORE" \
  +custom_reward_function.reward_kwargs.format_score="$FORMAT_SCORE" \
  +reward_model.reward_kwargs.llm_judge_kwargs.base_url="$VLLM_JUDGE_BASE_URL" \
  +reward_model.reward_kwargs.llm_judge_kwargs.api_key="$VLLM_JUDGE_API_KEY" \
  +reward_model.reward_kwargs.llm_judge_kwargs.model_name="$VLLM_JUDGE_MODEL_NAME" \
  +reward_model.reward_kwargs.llm_judge_kwargs.port="$VLLM_JUDGE_PORT" \
  reward_model.reward_kwargs.llm_judge_kwargs.timeout=$JUDGE_TIMEOUT \
  +reward_model.reward_kwargs.llm_judge_kwargs.prompt_path="$JUDGE_PROMPT_PATH" \
  +reward_model.reward_kwargs.llm_judge_kwargs.debug_output_dir="$JUDGE_DEBUG_OUTPUT_DIR" \
  reward_model.reward_kwargs.llm_judge_kwargs.max_concurrent_requests=32 \
  reward_model.reward_kwargs.llm_judge_kwargs.sleep_level=$VLLM_JUDGE_SLEEP_LEVEL \
  reward_model.reward_kwargs.llm_judge_kwargs.enable_sleep_mode=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$ACTOR_ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$ACTOR_REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU \
  critic.ppo_max_token_len_per_gpu=$CRITIC_PPO_MAX_TOKEN_LEN_PER_GPU \
  critic.forward_max_token_len_per_gpu=$CRITIC_FORWARD_MAX_TOKEN_LEN_PER_GPU \
  reward_model.forward_max_token_len_per_gpu=$REWARD_FORWARD_MAX_TOKEN_LEN_PER_GPU \
  data.max_prompt_length=$MAX_PROMPT_LENGTH \
  data.max_response_length=$MAX_RESPONSE_LENGTH \
  trainer.total_training_steps=$TRAINER_TOTAL_STEPS \
  trainer.total_epochs=$TRAINER_TOTAL_EPOCHS \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=$ULYSSES_SEQUENCE_PARALLEL_SIZE \
  actor_rollout_ref.ref.ulysses_sequence_parallel_size=$ULYSSES_SEQUENCE_PARALLEL_SIZE \
  critic.ulysses_sequence_parallel_size=$ULYSSES_SEQUENCE_PARALLEL_SIZE
