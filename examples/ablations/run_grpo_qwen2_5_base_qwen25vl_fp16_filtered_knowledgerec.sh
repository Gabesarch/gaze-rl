#!/bin/bash
#SBATCH --job-name=verl_grpo_qwen2_5vl_mix_all
#SBATCH --partition=pli-c
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=768G
#SBATCH --time=24:00:00
#SBATCH --array=1-3%1
#SBATCH --output=slurm/output/%x_%A_%a.log
#SBATCH --error=slurm/error/%x_%A_%a.log

##SBATCH --job-name=verl_grpo_qwen2_5
##SBATCH --nodes=1 
##SBATCH --mem=748G
##SBATCH --cpus-per-task=64
##SBATCH --gres=gpu:8
##SBATCH --time=72:00:00
##SBATCH --partition=pli-c
##SBATCH --output=slurm/output/output_%j.log
##SBATCH --error=slurm/error/error_%j.log

set -x
ENGINE=${1:-vllm}

# shellcheck source=/dev/null

source "./set_paths.sh"

cd "$REPO_ROOT/reason-vlm-rl"

# REWARD_FN_PATH="$REPO_ROOT/reason-vlm-rl/verl/utils/reward_score/string_match.py"
# REWARD_FN_PATH="$REPO_ROOT/reason-vlm-rl/verl/utils/reward_score/string_match_wtolerance.py"
# REWARD_FN_PATH="$REPO_ROOT/reason-vlm-rl/verl/utils/reward_score/math_verify_unified_wtolerance.py"
REWARD_FN_PATH="$REPO_ROOT/reason-vlm-rl/verl/utils/reward_score/math_verify_reward_type.py"
DATA_ROOT="$ROOT_PATH/reason_vlm_datasets"
IMAGE_ROOT="$DATA_ROOT"
SYSTEM_PROMPT="./examples/prompts/qwen2_5vl_datagen.txt"

# ALGORITHM_TAG="DAPO_w_dynamic_sampling"
# ALGORITHM_TAG="DAPO_wo_overlong_penalty"
# ALGORITHM_TAG="DAPO_off_policy_k4"
# ALGORITHM_TAG="GSPO"
# ALGORITHM_TAG="DAPO_freeze_vision_tower"
# ALGORITHM_TAG="DAPO_lr5e-7"
# ALGORITHM_TAG="DAPO_lr5e-6"
# ALGORITHM_TAG="DAPO_lr1e-5"
# ALGORITHM_TAG="DAPO_lr2e-6"
# ALGORITHM_TAG="DAPO_lr7e-6"
ALGORITHM_TAG="DAPO_fp16_math_verify"

DATE_TIME=$(date +%Y%m%d_%H%M%S)

MODE="chartocr-baseqwen2_5vl7b"
# MODE="chartocr-qwen3vl235b-distilled-qwen2_5vl7b"
# MODE="chartocr-intervl25235b-distilled-qwen2_5vl7b"
# MODE="chartocr-direct-answer-sft-qwen2_5vl7b"

if [ "$MODE" == "chartocr-baseqwen2_5vl7b" ]; then

  MODEL_PATH="$HF_HOME/Qwen/Qwen2.5-VL-7B-Instruct"
  
  DATE_TIME="20260111_121500"
  
  # # 100k unfiltered
  # TRAINER_EXPERIMENT_NAME="${ALGORITHM_TAG}_qwen2_5_vl_7b_train_KNOWLEDGE_AND_RECOGNITION_100k_${DATE_TIME}"
  # TRAIN_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_100k/train_rl.verl.jsonl"
  # VAL_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_100k/val_rl.verl.jsonl"

  # # filter 200k, keep 100k
  # TRAINER_EXPERIMENT_NAME="${ALGORITHM_TAG}_qwen2_5_vl_7b_train_KNOWLEDGE_AND_RECOGNITION_200k_KEEP100k_Qwen3VL_FILTERED_${DATE_TIME}"
  # TRAIN_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_200k/Qwen3VL_CRITERIONFILTERING_Knowledge_and_Recognition_200k_RL_20251205_030551_filters.verl.jsonl"
  # VAL_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_200k/Qwen3VL_CRITERIONFILTERING_Knowledge_and_Recognition_200k_RL_20251205_030551_filters_val.verl.jsonl"

  # # filter 400k, keep 100k - question & answer filtered
  # TRAINER_EXPERIMENT_NAME="${ALGORITHM_TAG}_qwen2_5_vl_7b_train_KNOWLEDGE_AND_RECOGNITION_400k_V2_KEEP100k_Qwen3VL_FILTERED_${DATE_TIME}"
  # TRAIN_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_V2_400k/Qwen3VL_CRITERIONFILTERINGV2_ANSWERFILTERING_Knowledge_and_Recognition_V2_400k_RL_20260103_212413_filters.verl.jsonl"
  # VAL_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_V2_400k/Qwen3VL_CRITERIONFILTERINGV2_ANSWERFILTERING_Knowledge_and_Recognition_V2_400k_RL_20260103_212413_filters_val.verl.jsonl"

  # # # filter 400k, keep 100k v2 - question filtered only
  # TRAINER_EXPERIMENT_NAME="${ALGORITHM_TAG}_qwen2_5_vl_7b_train_KNOWLEDGE_AND_RECOGNITION_400k_V2_KEEP100k_QUESTION_FILTERED_ONLY_${DATE_TIME}"
  # TRAIN_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_V2_400k/Qwen3VL_CRITERIONFILTERINGV2_Knowledge_and_Recognition_V2_400k_RL_20260103_212413_filters.verl.jsonl"
  # VAL_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_V2_400k/Qwen3VL_CRITERIONFILTERINGV2_Knowledge_and_Recognition_V2_400k_RL_20260103_212413_filters_val.verl.jsonl"

  # # 100k unfiltered v2
  TRAINER_EXPERIMENT_NAME="${ALGORITHM_TAG}_qwen2_5_vl_7b_train_KNOWLEDGE_AND_RECOGNITION_100k_V2_${DATE_TIME}"
  TRAIN_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_V2_100k/train_rl.verl.jsonl"
  VAL_FILES="/scratch/gpfs/ZHUANGL/gs1693/reason_vlm_datasets/KNOWLEDGE_AND_RECOGNITION_V2_100k/val_rl.verl.jsonl"


elif [ "$MODE" == "chartocr-qwen3vl235b-distilled-qwen2_5vl7b" ]; then

  DATE_TIME=$(date +%Y%m%d_%H%M%S)

  MODEL_PATH="${ROOT_PATH}/reason_vlm_datasets/checkpoints/sft/qwen2_5_vl_7b_full_sft_Qwen3VL_Chart_and_OCR_20251007_111324_20251008_103825_KVFUDPnw_lr1e-6_wd0.01_bs32_epochs10/checkpoint-264" # 1 epochs
  TRAINER_EXPERIMENT_NAME="${ALGORITHM_TAG}_qwen3vl235b_distilled_qwen2_5vl7b_train_chartocr_${DATE_TIME}"

  TRAIN_FILES="$DATA_ROOT/chart_and_ocr/train_rl.verl.jsonl"
  VAL_FILES="$DATA_ROOT/chart_and_ocr/val_rl.verl.jsonl"

# intervl25235b distilled
elif [ "$MODE" == "chartocr-intervl25235b-distilled-qwen2_5vl7b" ]; then

  MODEL_PATH="${ROOT_PATH}/reason_vlm_datasets/checkpoints/sft/qwen2_5_vl_7b_full_sft_InternVL3_5_Chart_and_OCR_20251006_172538_20251008_103942_J9hU99O0_lr1e-6_wd0.01_bs32_epochs10/checkpoint-538" # 2 epochs

  # date time
  DATE_TIME=$(date +%Y%m%d_%H%M%S)
  DATE_TIME="20251009_025237"
  TRAINER_EXPERIMENT_NAME="${ALGORITHM_TAG}_intervl25235b_distilled_qwen2_5vl7b_train_chartocr_${DATE_TIME}"

  TRAIN_FILES="$DATA_ROOT/chart_and_ocr/train_rl.verl.jsonl"
  VAL_FILES="$DATA_ROOT/chart_and_ocr/val_rl.verl.jsonl"

# direct answer sft
elif [ "$MODE" == "chartocr-direct-answer-sft-qwen2_5vl7b" ]; then

  MODEL_PATH="${ROOT_PATH}/reason_vlm_datasets/checkpoints/sft/qwen2_5_vl_7b_full_sft_allsamples_chartocr_sft_direct_answer_train_20251003_172311_G1txm4ay_lr1e-6_wd0.01_bs32_epochs10/checkpoint-626" # 2 epochs

  # date time
  DATE_TIME=$(date +%Y%m%d_%H%M%S)
  TRAINER_EXPERIMENT_NAME="${ALGORITHM_TAG}_qwen2_5_vl_7b_train_chartocr_direct_answer_${DATE_TIME}"

  TRAIN_FILES="$DATA_ROOT/chart_and_ocr/train_rl.verl.jsonl"
  VAL_FILES="$DATA_ROOT/chart_and_ocr/val_rl.verl.jsonl"

  SYSTEM_PROMPT="./examples/prompts/qwen2_5vl_nothinking.txt"
  REWARD_FN_PATH="$REPO_ROOT/reason-vlm-rl/verl/utils/reward_score/string_match_nothinking.py"

fi

SAVE_ROOT="$ROOT_PATH"

# TRAIN_FILES="$DATA_ROOT/chart_and_ocr/train_rl.verl.debug.jsonl"
# VAL_FILES="$DATA_ROOT/chart_and_ocr/train_rl.verl.debug.jsonl"

# 1) Force offline everywhere
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

for dir in "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$VLLM_CACHE_ROOT"; do
  [ -n "$dir" ] && mkdir -p "$dir"
done

module load proxy/default
# export WANDB_MODE=offline
[ -n "$WANDB_DIR" ] && mkdir -p "$WANDB_DIR"

# # export VLLM_ATTENTION_BACKEND=XFORMERS

export TQDM_MININTERVAL=10

NUM_GPUS=8 # number of gpus on node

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

# sets dynamic batch size based on total tokens
# decrease this if you are getting OOM errors
MAX_TOKENS_DYNAMIC_BSZ=32768

### RUNTIME PARAMETERS

# Data Processing Parameters
TRAIN_BATCH_SIZE=256
# TRAIN_BATCH_SIZE=1024 # off-policy 8
# TRAIN_BATCH_SIZE=512 # off-policy 4
# TRAIN_BATCH_SIZE=384 # off-policy 3
MAX_PROMPT_LENGTH=18384
MAX_RESPONSE_LENGTH=$((1024 * 10))
# MAX_RESPONSE_LENGTH=$((1024 * 8))
FILTER_OVERLONG_PROMPTS=True
TRUNCATION='error'
IMAGE_KEY='images'
PROMPT_KEY='prompt'
MAX_PIXELS=9585216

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
ACTOR_CLIP_GRAD=1.0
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
# DAPO
LOSS_AGG_MODE="token-mean"
ADV_ESTIMATOR=grpo
LOSS_MODE=vanilla
CLIP_RATIO_LOW=0.2
CLIP_RATIO_HIGH=0.28 

# # GSPO
# ADV_ESTIMATOR=grpo
# LOSS_MODE=gspo
# LOSS_AGG_MODE="seq-mean-token-mean"
# CLIP_RATIO_LOW=0.0003 # as recommended by the paper, see Sec. 5.1
# CLIP_RATIO_HIGH=0.0004 # as recommended by the paper, see Sec. 5.1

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
FORMAT_SCORE=0.2

# Trainer Parameters
TRAINER_PROJECT_NAME='verl'
NUM_VAL_GENERATIONS=16

# off policy 2
TRAINER_SAVE_FREQ=40
TRAINER_TEST_FREQ=40
ACTOR_LR_WARMUP_STEPS=40

# # off-policy 4
# TRAINER_SAVE_FREQ=20
# TRAINER_TEST_FREQ=20
# ACTOR_LR_WARMUP_STEPS=5

TRAINER_ESI_REDUNDANT_TIME=1500

TRAINER_TOTAL_STEPS=400 # set to none if want to derive from epochs
TRAINER_TOTAL_EPOCHS=20
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-$SAVE_ROOT/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}}"

# print nodelist of current job
squeue -u "${SLURM_JOB_USER:-$USER}"

# Slurm end-time -> env var used by should_save_ckpt_esi(...)
if [ -n "$SLURM_JOB_ID" ]; then
  END_TIME=$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*EndTime=\([^ ]*\).*/\1/p')
  if [ -n "$END_TIME" ] && [ "$END_TIME" != "Unknown" ]; then
    export MLP_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP=$(date -d "$END_TIME" +%s)
  fi
fi



# python3 -m verl.trainer.main_ppo \
python3 -m recipe.dapo.main_dapo \
    algorithm.adv_estimator=$ADV_ESTIMATOR \
    algorithm.use_kl_in_reward=${USE_KL_IN_REWARD} \
    algorithm.kl_ctrl.kl_coef=${KL_COEF} \
    algorithm.filter_groups.enable=${ENABLE_FILTER_GROUPS} \
    algorithm.filter_groups.max_num_gen_batches=${MAX_NUM_GEN_BATCHES} \
    algorithm.filter_groups.metric=${FILTER_GROUPS_METRICS} \
    data.train_files=$TRAIN_FILES \
    data.val_files=$VAL_FILES \
    data.shuffle=True \
    data.filter_overlong_prompts_workers=32 \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.gen_batch_size=${GEN_PROMPT_BSZ} \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=$FILTER_OVERLONG_PROMPTS \
    data.truncation=$TRUNCATION \
    data.image_key=$IMAGE_KEY \
    data.max_pixels=$MAX_PIXELS \
    data.prompt_key=$PROMPT_KEY \
    data.image_root=$IMAGE_ROOT \
    data.system_prompt=$SYSTEM_PROMPT \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=$ACTOR_LR \
    actor_rollout_ref.actor.optim.lr_warmup_steps=$ACTOR_LR_WARMUP_STEPS \
    actor_rollout_ref.actor.optim.clip_grad=$ACTOR_CLIP_GRAD \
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
    reward_model.reward_manager=dapo \
    reward_model.overlong_buffer.enable=${ENABLE_OVERLONG_BUFFER} \
    reward_model.overlong_buffer.len=${OVERLONG_BUFFER_LEN} \
    reward_model.overlong_buffer.penalty_factor=${OVERLONG_PENALTY_FACTOR} \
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
    trainer.esi_redundant_time=$TRAINER_ESI_REDUNDANT_TIME \
    trainer.total_epochs=$TRAINER_TOTAL_EPOCHS \
    trainer.total_training_steps=$TRAINER_TOTAL_STEPS \
    trainer.validation_data_dir="$DEFAULT_LOCAL_DIR/validation_data" \
    trainer.log_val_generations=$NUM_VAL_GENERATIONS \
    custom_reward_function.path=$REWARD_FN_PATH \
    custom_reward_function.name=compute_score_from_data_source \
    reward_model.use_dynamic_bsz=$REWARD_USE_DYNAMIC_BSZ \
    reward_model.forward_max_token_len_per_gpu=$REWARD_FORWARD_MAX_TOKEN_LEN_PER_GPU \
    +custom_reward_function.reward_kwargs.format_score=$FORMAT_SCORE $@

    # reward_model.reward_manager=dapo \
    # reward_model.reward_kwargs.overlong_buffer_cfg.enable=${ENABLE_OVERLONG_BUFFER} \
    # reward_model.reward_kwargs.overlong_buffer_cfg.len=${OVERLONG_BUFFER_LEN} \
    # reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=${OVERLONG_PENALTY_FACTOR} \
    # reward_model.reward_kwargs.overlong_buffer_cfg.log=False \
    # reward_model.reward_kwargs.max_resp_len=${MAX_RESPONSE_LENGTH} \
