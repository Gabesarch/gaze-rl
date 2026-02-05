#!/bin/bash
#SBATCH --job-name=verl_grpo_qwen3vl_mix_all
#SBATCH --partition=ailab
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=1198G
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
ENGINE=${1:-vllm}

# export CUDA_VISIBLE_DEVICES=0,1,2,3
# export HYDRA_FULL_ERROR=1

NUM_GPUS=8 # number of gpus on node

# shellcheck source=/dev/null

NORMALIZE_BBOX_TO_1000=false

source "./set_paths.sh"

cd "$REPO_ROOT/reason-vlm-rl"

REWARD_FN_PATH="$REPO_ROOT/reason-vlm-rl/verl/utils/reward_score/math_verify_reward_type_boxed.py"

DATA_ROOT="$ROOT_PATH/reason_vlm_datasets"
IMAGE_ROOT="$DATA_ROOT"
SYSTEM_PROMPT="./examples/prompts/system_prompt_chatting.txt"

ALGORITHM_TAG="GSPO_fp16_math_verify"

DATE_TIME=$(date +%Y%m%d_%H%M%S)

# vLLM judge server settings
START_VLLM_JUDGE_SERVER=1
VLLM_JUDGE_PORT=51001
VLLM_JUDGE_API_KEY=qwen
# VLLM_JUDGE_MODEL_PATH="/scratch/gpfs/ZHUANGL/gs1693/hf_cache/Qwen/Qwen3-4B-Instruct-2507"
VLLM_JUDGE_MODEL_PATH="/scratch/gpfs/ZHUANGL/gs1693/hf_cache/Qwen/Qwen3-32B"
VLLM_JUDGE_MODEL_NAME="qwen_vllm"
VLLM_JUDGE_BASE_URL="http://localhost:${VLLM_JUDGE_PORT}/v1"

# reward model / LLM judge args
REWARD_MANAGER="dapo_vllm_judge"
JUDGE_PROMPT_PATH="$REPO_ROOT/reason-vlm-rl/examples/prompts/llm_judge_reference.txt"
JUDGE_MAX_TOKENS=2048
JUDGE_TEMPERATURE=0.7
JUDGE_TOP_P=0.8
JUDGE_TOP_K=20
JUDGE_MIN_P=0
JUDGE_SCORE_SCALE="0_to_1"
JUDGE_ENABLE_SLEEP_MODE=True
JUDGE_SLEEP_LEVEL=1
JUDGE_TIMEOUT=120
JUDGE_MAX_CONCURRENT_REQUESTS=256
JUDGE_DEBUG_ENABLED=False
JUDGE_DEBUG_MAX_ITEMS=9999999
JUDGE_DEBUG_EVERY=1
JUDGE_LOG_OUTPUTS=True
INSTRUCTION_FOLLOWING_REWARD_WEIGHT=0.5

REWARD_OVERLONG_LOG=False

MODE="chartocr-baseqwen3vl7b"

MODEL_PATH="$HF_HOME/Qwen/Qwen3-VL-8B-Instruct"

# filter 400k v2, keep 100k, question & answer filtering
TRAINER_EXPERIMENT_NAME="${ALGORITHM_TAG}_qwen3vl_8b_instruct_openendedinstructionfollowing_LLMJUDGE_${DATE_TIME}"
TRAIN_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/OPEN_ENDED_INSTRUCTION_FOLLOWING_100k/train_rl.verl.jsonl"
VAL_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/OPEN_ENDED_INSTRUCTION_FOLLOWING_100k/val_rl.verl.jsonl"

NORMALIZE_BBOX_TO_1000=true

SAVE_ROOT="$ROOT_PATH"

# 1) Force offline everywhere
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

for dir in "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$VLLM_CACHE_ROOT"; do
  [ -n "$dir" ] && mkdir -p "$dir"
done

# export WANDB_MODE=disabled
module load proxy/default
[ -n "$WANDB_DIR" ] && mkdir -p "$WANDB_DIR"

# # export VLLM_ATTENTION_BACKEND=XFORMERS

if [ "$NUM_GPUS" -eq 4 ]; then
  GPU_MEMORY_UTILIZATION_LLM_JUDGE=0.3
elif [ "$NUM_GPUS" -eq 8 ]; then
  GPU_MEMORY_UTILIZATION_LLM_JUDGE=0.2
else
  echo "Error: Unsupported NUM_GPUS ${NUM_GPUS} for setting GPU_MEMORY_UTILIZATION_LLM_JUDGE"
  exit 1
fi

export TQDM_MININTERVAL=10

# Add a cleanup function to kill the vLLM server on script exit
cleanup() {
  echo "[INFO] Cleaning up resources..."
  # Find and kill the vLLM server process
  if pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo "[INFO] Killing vLLM server process..."
    pkill -f "vllm serve"
  fi
  exit 0
}

# # Set trap to call cleanup function on script exit, including Ctrl+C (SIGINT)
trap cleanup EXIT INT TERM

if [ "$START_VLLM_JUDGE_SERVER" -eq 1 ]; then
  VLLM_JUDGE_LOG_DIR=${VLLM_JUDGE_LOG_DIR:-"$ROOT_PATH/vllm_logs"}
  mkdir -p "$VLLM_JUDGE_LOG_DIR"
  echo "Starting vLLM judge server at port ${VLLM_JUDGE_PORT}"
  VLLM_SERVER_DEV_MODE=1 vllm serve "$VLLM_JUDGE_MODEL_PATH" \
      --port "$VLLM_JUDGE_PORT" \
      --served-model-name "$VLLM_JUDGE_MODEL_NAME" \
      --gpu-memory-utilization $GPU_MEMORY_UTILIZATION_LLM_JUDGE \
      --tensor-parallel-size $NUM_GPUS \
      --uvicorn-log-level info \
      --max-model-len 32768 \
      --enable-sleep-mode \
      --chat-template /scratch/gpfs/ZHUANGL/gs1693/hf_cache/Qwen/Qwen3-32B/qwen3_nonthinking.jinja \
      --api-key "$VLLM_JUDGE_API_KEY" > "${VLLM_JUDGE_LOG_DIR}/vllm_judge_${VLLM_JUDGE_PORT}_$(date '+%Y-%m-%d_%H-%M-%S').txt" 2>&1 &

  echo "Waiting for vLLM judge server to be ready..."
  for i in $(seq 1 90); do
    if curl -s -H "Authorization: Bearer ${VLLM_JUDGE_API_KEY}" "http://localhost:${VLLM_JUDGE_PORT}/v1/models" >/dev/null; then
      echo "vLLM judge server is ready."
      break
    fi
    sleep 10
  done

  # Put the judge model to sleep after loading
  curl -s -X POST "http://localhost:${VLLM_JUDGE_PORT}/sleep?level=1" >/dev/null
  echo "Waiting for vLLM judge server to enter sleep..."
  for i in $(seq 1 60); do
    status=$(curl -s "http://localhost:${VLLM_JUDGE_PORT}/is_sleeping" | tr -d '[:space:]')
    if echo "$status" | grep -q "true"; then
      echo "vLLM judge server is sleeping."
      break
    fi
    sleep 1
  done
fi

export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_DISABLE=0
# single node
export NCCL_P2P_LEVEL=NVL     # prefer NVLink over PCIe
export NCCL_IB_DISABLE=1      # no network for single-node
export NCCL_NVLS_ENABLE=0     # no NVSwitch on this box

# export VLLM_ALLREDUCE_USE_SYMM_MEM=0

# # debugging
# export HYDRA_FULL_ERROR=1
# export VLLM_LOGGING_LEVEL=DEBUG
# export CUDA_LAUNCH_BLOCKING=1
# export NCCL_DEBUG=TRACE
# export VLLM_TRACE_FUNCTION=1

# # sets dynamic batch size based on total tokens
# # decrease this if you are getting OOM errors
# MAX_TOKENS_DYNAMIC_BSZ=32768

### RUNTIME PARAMETERS

MAX_TOKENS_DYNAMIC_BSZ=28672

# Data Processing Parameters
TRAIN_BATCH_SIZE=256
# TRAIN_BATCH_SIZE=1024 # off-policy 8
# TRAIN_BATCH_SIZE=512 # off-policy 4
# TRAIN_BATCH_SIZE=384 # off-policy 3
MAX_PROMPT_LENGTH=14336
MAX_RESPONSE_LENGTH=14336
# MAX_RESPONSE_LENGTH=$((1024 * 8))
FILTER_OVERLONG_PROMPTS=True
TRUNCATION='error'
IMAGE_KEY='images'
PROMPT_KEY='prompt'

# sets dynamic batch size based on total tokens
# decrease this if you are getting OOM errors

# write an assertion that MAX_TOKENS_DYNAMIC_BSZ must be atleast MAX_PROMPT_LENGTH+MAX_RESPONSE_LENGTH
if [ $MAX_TOKENS_DYNAMIC_BSZ -lt $((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) ]; then
  echo "Error: MAX_TOKENS_DYNAMIC_BSZ ($MAX_TOKENS_DYNAMIC_BSZ) must be at least MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH ($((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)))"
  exit 1
fi

ENABLE_OVERLONG_BUFFER=True
OVERLONG_BUFFER_LEN=$((1024 * 2))
OVERLONG_PENALTY_FACTOR=1.0

TRAIN_PROMPT_BSZ=$TRAIN_BATCH_SIZE

DTYPE="float16"
# DTYPE="bfloat16"

# ENABLE_FILTER_GROUPS=True
# GEN_PROMPT_BSZ=$((TRAIN_PROMPT_BSZ * 2))
ENABLE_FILTER_GROUPS=False
GEN_PROMPT_BSZ=$TRAIN_PROMPT_BSZ
FILTER_GROUPS_METRICS=accuracy
MAX_NUM_GEN_BATCHES=5

# Model Configuration
# MODEL_PATH="$HF_HOME/Qwen/Qwen2.5-VL-3B-Instruct"

# Actor Training Parameters
# ACTOR_LR=5e-6 # best LR for qwen3vl distilled
# ACTOR_LR=5e-7 # best LR for qwen3vl distilled
ACTOR_LR=1e-6 # best LR for qwen3vl distilled
ACTOR_PPO_MINI_BATCH_SIZE=128
ACTOR_USE_DYNAMIC_BSZ=True
ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
# KL loss
# ACTOR_USE_KL_LOSS=True
# ACTOR_KL_LOSS_COEF=0.01
# ACTOR_KL_LOSS_TYPE='low_var_kl'
# ACTOR_ENTROPY_COEFF=0
## DAPO
ACTOR_USE_KL_LOSS=False
ACTOR_KL_LOSS_COEF=0.0
ACTOR_KL_LOSS_TYPE='low_var_kl'
ACTOR_ENTROPY_COEFF=0

USE_KL_IN_REWARD=False
KL_COEF=0

ACTOR_USE_FSDP_PARAM_OFFLOAD=False
ACTOR_FSDP_CONFIG_PARAM_OFFLOAD=False
ACTOR_STRATEGY="fsdp"

# freeze vision tower
FREEZE_VISION_TOWER=False

CLIP_RATIO_C=10.0
# # DAPO
# LOSS_AGG_MODE="token-mean"
# ADV_ESTIMATOR=grpo
# LOSS_MODE=vanilla
# CLIP_RATIO_LOW=0.2
# CLIP_RATIO_HIGH=0.28 

# MAX_PIXELS=$((3072 * 3072))

# MAX_PIXELS=$((2500 * 2500))
MAX_PIXELS=$((2944 * 2944))

# GSPO
ADV_ESTIMATOR=grpo
LOSS_MODE=gspo
LOSS_AGG_MODE="seq-mean-token-mean"
CLIP_RATIO_LOW=0.0003 # as recommended by the paper, see Sec. 5.1
CLIP_RATIO_HIGH=0.0004 # as recommended by the paper, see Sec. 5.1

# Actor Rollout Parameters
ACTOR_ROLLOUT_USE_DYNAMIC_BSZ=True
ACTOR_ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
ACTOR_ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE=1
ACTOR_ROLLOUT_NAME=vllm
ACTOR_ROLLOUT_GPU_MEMORY_UTILIZATION=0.7
ACTOR_ROLLOUT_ENABLE_PREFIX_CACHING=True
ACTOR_ROLLOUT_ENABLE_CHUNKED_PREFILL=False
ACTOR_ROLLOUT_ENFORCE_EAGER=False # True saves memory but is slower (slightly)
ACTOR_ROLLOUT_FREE_CACHE_ENGINE=True
ACTOR_ROLLOUT_N=8
MAX_NUM_BATCHED_TOKENS=8192 # max number of tokens in a batch
# MAX_NUM_BATCHED_TOKENS=2048 # max number of tokens in a batch
MAX_NUM_SEQS=1024 # max number of sequences for rollouts
# MAX_NUM_SEQS=512 # max number of sequences for rollouts
ACTOR_ROLLOUT_TEMPERATURE=1.0
ACTOR_ROLLOUT_TEMPERATURE_VAL=0.7
ACTOR_ROLLOUT_TOP_P=1.0
ACTOR_ROLLOUT_TOP_K=-1

# Actor Reference Model Parameters
ACTOR_REF_USE_DYNAMIC_BSZ=True
ACTOR_REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
ACTOR_REF_FSDP_CONFIG_PARAM_OFFLOAD=True

# Critic Parameters
CRITIC_USE_DYNAMIC_BSZ=True
CRITIC_PPO_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
CRITIC_FORWARD_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
CRITIC_FORWARD_MICRO_BATCH_SIZE_PER_GPU=16
CRITIC_WARMUP=0

# Reward Model Parameters
REWARD_USE_DYNAMIC_BSZ=True
REWARD_FORWARD_MAX_TOKEN_LEN_PER_GPU=$MAX_TOKENS_DYNAMIC_BSZ
# FORMAT_SCORE=0.2
FORMAT_SCORE=0.4 # !!!!! CHANGED FOR OPEN ENDED REMOVE FOR MIX ALL

# Trainer Parameters
TRAINER_PROJECT_NAME='verl'
NUM_VAL_GENERATIONS=16

# off policy 2
TRAINER_SAVE_FREQ=40
TRAINER_TEST_FREQ=40
ACTOR_LR_WARMUP_STEPS=40

TRAINER_ESI_REDUNDANT_TIME=1500  # 25 min buffer before SLURM end time

# # off-policy 4
# TRAINER_SAVE_FREQ=20
# TRAINER_TEST_FREQ=20
# ACTOR_LR_WARMUP_STEPS=5

TRAINER_TOTAL_STEPS=400 # set to none if want to derive from epochs
TRAINER_TOTAL_EPOCHS=20
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-$SAVE_ROOT/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}}"
JUDGE_DEBUG_OUTPUT_DIR="${JUDGE_DEBUG_OUTPUT_DIR:-$DEFAULT_LOCAL_DIR/llm_judge_debug}"

# print nodelist of current job
squeue -u "${SLURM_JOB_USER:-$USER}"

# Slurm end-time -> env var used by should_save_ckpt_esi(...)
if [ -n "$SLURM_JOB_ID" ]; then
  END_TIME=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*EndTime=\([^ ]*\).*/\1/p')
  if [ -n "$END_TIME" ] && [ "$END_TIME" != "Unknown" ]; then
    export MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP=$(date -d "$END_TIME" +%s)
  fi
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$ADV_ESTIMATOR \
    algorithm.use_kl_in_reward=${USE_KL_IN_REWARD} \
    algorithm.kl_ctrl.kl_coef=${KL_COEF} \
    data.train_files=$TRAIN_FILES \
    data.val_files=$VAL_FILES \
    data.shuffle=True \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=$FILTER_OVERLONG_PROMPTS \
    data.filter_overlong_prompts_workers=64 \
    data.truncation=$TRUNCATION \
    data.image_key=$IMAGE_KEY \
    data.prompt_key=$PROMPT_KEY \
    data.max_pixels=$MAX_PIXELS \
    data.normalize_bbox_to_1000=$NORMALIZE_BBOX_TO_1000 \
    data.image_root=$IMAGE_ROOT \
    data.system_prompt=$SYSTEM_PROMPT \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=$ACTOR_LR \
    actor_rollout_ref.actor.optim.lr_warmup_steps=$ACTOR_LR_WARMUP_STEPS \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ACTOR_PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.use_dynamic_bsz=$ACTOR_USE_DYNAMIC_BSZ \
    actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE} \
    actor_rollout_ref.actor.policy_loss.loss_mode=${LOSS_MODE} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.actor.use_kl_loss=$ACTOR_USE_KL_LOSS \
    actor_rollout_ref.actor.kl_loss_coef=$ACTOR_KL_LOSS_COEF \
    actor_rollout_ref.actor.kl_loss_type=$ACTOR_KL_LOSS_TYPE \
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO_LOW} \
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH} \
    actor_rollout_ref.actor.clip_ratio_c=$CLIP_RATIO_C \
    actor_rollout_ref.actor.entropy_coeff=$ACTOR_ENTROPY_COEFF \
    actor_rollout_ref.actor.strategy=$ACTOR_STRATEGY \
    actor_rollout_ref.actor.freeze_vision_tower=$FREEZE_VISION_TOWER \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=$ACTOR_USE_FSDP_PARAM_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$ACTOR_FSDP_CONFIG_PARAM_OFFLOAD \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ACTOR_ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.actor.dtype=$DTYPE \
    actor_rollout_ref.rollout.dtype=$DTYPE \
    actor_rollout_ref.rollout.name=$ENGINE \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ACTOR_ROLLOUT_GPU_MEMORY_UTILIZATION \
    actor_rollout_ref.rollout.enable_prefix_caching=$ACTOR_ROLLOUT_ENABLE_PREFIX_CACHING \
    actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS \
    actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS \
    actor_rollout_ref.rollout.enable_chunked_prefill=$ACTOR_ROLLOUT_ENABLE_CHUNKED_PREFILL \
    actor_rollout_ref.rollout.enforce_eager=$ACTOR_ROLLOUT_ENFORCE_EAGER \
    actor_rollout_ref.rollout.free_cache_engine=$ACTOR_ROLLOUT_FREE_CACHE_ENGINE \
    actor_rollout_ref.rollout.temperature=$ACTOR_ROLLOUT_TEMPERATURE \
    actor_rollout_ref.rollout.top_p=$ACTOR_ROLLOUT_TOP_P \
    actor_rollout_ref.rollout.top_k=$ACTOR_ROLLOUT_TOP_K \
    actor_rollout_ref.rollout.n=$ACTOR_ROLLOUT_N \
    actor_rollout_ref.rollout.val_kwargs.temperature=${ACTOR_ROLLOUT_TEMPERATURE_VAL} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${ACTOR_ROLLOUT_TOP_P} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${ACTOR_ROLLOUT_TOP_K} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=$ACTOR_ROLLOUT_USE_DYNAMIC_BSZ \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$ACTOR_ROLLOUT_LOG_PROB_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=$ACTOR_REF_USE_DYNAMIC_BSZ \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$ACTOR_REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.ref.fsdp_config.param_offload=$ACTOR_REF_FSDP_CONFIG_PARAM_OFFLOAD \
    reward_model.reward_manager=$REWARD_MANAGER \
    +reward_model.reward_kwargs.llm_judge_kwargs.base_url="$VLLM_JUDGE_BASE_URL" \
    +reward_model.reward_kwargs.llm_judge_kwargs.api_key="${VLLM_JUDGE_API_KEY}" \
    +reward_model.reward_kwargs.llm_judge_kwargs.model_name="${VLLM_JUDGE_MODEL_NAME}" \
    +reward_model.reward_kwargs.llm_judge_kwargs.port="${VLLM_JUDGE_PORT}" \
    +reward_model.reward_kwargs.llm_judge_kwargs.prompt_path="$JUDGE_PROMPT_PATH" \
    +reward_model.reward_kwargs.llm_judge_kwargs.max_tokens=$JUDGE_MAX_TOKENS \
    +reward_model.reward_kwargs.llm_judge_kwargs.temperature=$JUDGE_TEMPERATURE \
    +reward_model.reward_kwargs.llm_judge_kwargs.top_p=$JUDGE_TOP_P \
    +reward_model.reward_kwargs.llm_judge_kwargs.top_k=$JUDGE_TOP_K \
    +reward_model.reward_kwargs.llm_judge_kwargs.min_p=$JUDGE_MIN_P \
    +reward_model.reward_kwargs.llm_judge_kwargs.score_scale=$JUDGE_SCORE_SCALE \
    +reward_model.reward_kwargs.llm_judge_kwargs.enable_sleep_mode=$JUDGE_ENABLE_SLEEP_MODE \
    +reward_model.reward_kwargs.llm_judge_kwargs.sleep_level=$JUDGE_SLEEP_LEVEL \
    +reward_model.reward_kwargs.llm_judge_kwargs.timeout=$JUDGE_TIMEOUT \
    +reward_model.reward_kwargs.llm_judge_kwargs.max_concurrent_requests=$JUDGE_MAX_CONCURRENT_REQUESTS \
    +reward_model.reward_kwargs.llm_judge_kwargs.debug_enabled=$JUDGE_DEBUG_ENABLED \
    +reward_model.reward_kwargs.llm_judge_kwargs.debug_output_dir="$JUDGE_DEBUG_OUTPUT_DIR" \
    +reward_model.reward_kwargs.llm_judge_kwargs.debug_max_items=$JUDGE_DEBUG_MAX_ITEMS \
    +reward_model.reward_kwargs.llm_judge_kwargs.debug_every=$JUDGE_DEBUG_EVERY \
    +reward_model.reward_kwargs.llm_judge_kwargs.log_outputs=$JUDGE_LOG_OUTPUTS \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=${ENABLE_OVERLONG_BUFFER} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.len=${OVERLONG_BUFFER_LEN} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=${OVERLONG_PENALTY_FACTOR} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.log=${REWARD_OVERLONG_LOG} \
    +reward_model.reward_kwargs.max_resp_len=${MAX_RESPONSE_LENGTH} \
    +reward_model.reward_kwargs.format_score=${FORMAT_SCORE} \
    +reward_model.reward_kwargs.instruction_following_reward_weight=${INSTRUCTION_FOLLOWING_REWARD_WEIGHT} \
    critic.use_dynamic_bsz=$CRITIC_USE_DYNAMIC_BSZ \
    critic.ppo_max_token_len_per_gpu=$CRITIC_PPO_MAX_TOKEN_LEN_PER_GPU \
    critic.forward_max_token_len_per_gpu=$CRITIC_FORWARD_MAX_TOKEN_LEN_PER_GPU \
    critic.forward_micro_batch_size_per_gpu=$CRITIC_FORWARD_MICRO_BATCH_SIZE_PER_GPU \
    trainer.critic_warmup=$CRITIC_WARMUP \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=$TRAINER_PROJECT_NAME \
    trainer.experiment_name=$TRAINER_EXPERIMENT_NAME \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=$TRAINER_SAVE_FREQ \
    trainer.test_freq=$TRAINER_TEST_FREQ \
    trainer.default_local_dir=$DEFAULT_LOCAL_DIR \
    trainer.total_epochs=$TRAINER_TOTAL_EPOCHS \
    trainer.total_training_steps=$TRAINER_TOTAL_STEPS \
    trainer.log_val_generations=$NUM_VAL_GENERATIONS \
    trainer.esi_redundant_time=$TRAINER_ESI_REDUNDANT_TIME \
    trainer.validation_data_dir="$DEFAULT_LOCAL_DIR/validation_data" \
    custom_reward_function.path=$REWARD_FN_PATH \
    custom_reward_function.name=compute_score_from_data_source \
    reward_model.use_dynamic_bsz=$REWARD_USE_DYNAMIC_BSZ \
    reward_model.forward_max_token_len_per_gpu=$REWARD_FORWARD_MAX_TOKEN_LEN_PER_GPU \
    +custom_reward_function.reward_kwargs.format_score=$FORMAT_SCORE

    # reward_model.reward_manager=dapo \
    # reward_model.reward_kwargs.overlong_buffer_cfg.enable=${ENABLE_OVERLONG_BUFFER} \
    # reward_model.reward_kwargs.overlong_buffer_cfg.len=${OVERLONG_BUFFER_LEN} \
    # reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=${OVERLONG_PENALTY_FACTOR} \
    # reward_model.reward_kwargs.overlong_buffer_cfg.log=False \
    # reward_model.reward_kwargs.max_resp_len=${MAX_RESPONSE_LENGTH} \
