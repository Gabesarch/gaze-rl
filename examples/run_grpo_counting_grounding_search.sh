#!/bin/bash
#SBATCH --job-name=verl_grpo_cgs
#SBATCH --nodes=1
#SBATCH --mem=500G
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00
#SBATCH --partition=pli
#SBATCH --account=vlmrl
#SBATCH --exclusive
#SBATCH --mail-type=ALL
#SBATCH --mail-user=lc1556@princeton.edu
#SBATCH --output=slurm/output/output_%j.log
#SBATCH --error=slurm/error/error_%j.log

set -x
ENGINE=${1:-vllm}

# Enable outbound access via the Princeton proxy (CSES whitelist for APIs/W&B)
module load proxy/default 

source "./set_paths.sh"

cd "$REPO_ROOT/reason-vlm-rl"

REWARD_FN_PATH="$REPO_ROOT/reason-vlm-rl/verl/utils/reward_score/counting_grounding_search_reward.py"
DATA_ROOT="$ROOT_PATH/reason_vlm_datasets"
IMAGE_ROOT="$DATA_ROOT"
SYSTEM_PROMPT="./examples/prompts/qwen2_5vl_datagen.txt"

MODEL_PATH="$HF_HOME/Qwen/Qwen2.5-VL-7B-Instruct"
SAVE_ROOT="$ROOT_PATH"

TRAIN_FILES="$DATA_ROOT/counting_grounding_search_122k_v2/train_rl.verl.jsonl"
VAL_FILES="$DATA_ROOT/counting_grounding_search_122k_v2/val_rl.verl.jsonl"

# 1) Force offline everywhere
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

for dir in "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$VLLM_CACHE_ROOT"; do
  [ -n "$dir" ] && mkdir -p "$dir"
done

export WANDB_PROJECT="qwen2_5vl_rl"
export WANDB_RUN_NAME="112k counting grounding search"  # update per experiment
export WANDB_MODE=online
WANDB_DIR="$ROOT_PATH"
export WANDB_DIR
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

### RUNTIME PARAMETERS

# Data Processing Parameters
# TRAIN_BATCH_SIZE=512
TRAIN_BATCH_SIZE=128
MAX_PROMPT_LENGTH=8192
MAX_RESPONSE_LENGTH=8192
FILTER_OVERLONG_PROMPTS=True
TRUNCATION='error'
IMAGE_KEY='images'
PROMPT_KEY='prompt'

# Model Configuration
# MODEL_PATH="$HF_HOME/Qwen/Qwen2.5-VL-3B-Instruct"

# Actor Training Parameters
ACTOR_LR=1e-6
ACTOR_PPO_MINI_BATCH_SIZE=128
ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU=8
ACTOR_USE_KL_LOSS=True
ACTOR_KL_LOSS_COEF=0.01
ACTOR_KL_LOSS_TYPE='low_var_kl'
ACTOR_ENTROPY_COEFF=0
ACTOR_USE_FSDP_PARAM_OFFLOAD=False
ACTOR_FSDP_CONFIG_PARAM_OFFLOAD=False
ACTOR_STRATEGY="fsdp2"

# Actor Rollout Parameters
ACTOR_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=8
ACTOR_ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE=1
ACTOR_ROLLOUT_NAME=vllm
ACTOR_ROLLOUT_GPU_MEMORY_UTILIZATION=0.7
ACTOR_ROLLOUT_ENABLE_CHUNKED_PREFILL=False
ACTOR_ROLLOUT_ENFORCE_EAGER=False
ACTOR_ROLLOUT_FREE_CACHE_ENGINE=True
ACTOR_ROLLOUT_N=8
MAX_NUM_BATCHED_TOKENS=8192 # max number of tokens in a batch
MAX_NUM_SEQS=1024 # max number of sequences for rollouts

# Actor Reference Model Parameters
ACTOR_REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=20
ACTOR_REF_FSDP_CONFIG_PARAM_OFFLOAD=True

# Critic Parameters
CRITIC_WARMUP=0

# Trainer Parameters
TRAINER_PROJECT_NAME='verl'
TRAINER_EXPERIMENT_NAME='qwen2_5_vl_7b_counting_grounding_search'
TRAINER_SAVE_FREQ=20
TRAINER_TEST_FREQ=5
TRAINER_TOTAL_EPOCHS=10
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-$SAVE_ROOT/checkpoints/${TRAINER_PROJECT_NAME}/${TRAINER_EXPERIMENT_NAME}}"


# print nodelist of current job
squeue -u "${SLURM_JOB_USER:-$USER}"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN_FILES \
    data.val_files=$VAL_FILES \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=True \
    data.truncation=$TRUNCATION \
    data.image_key=$IMAGE_KEY \
    data.prompt_key=$PROMPT_KEY \
    data.image_root=$IMAGE_ROOT \
    data.system_prompt=$SYSTEM_PROMPT \
    actor_rollout_ref.model.path=$MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=$ACTOR_LR \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ACTOR_PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.actor.use_kl_loss=$ACTOR_USE_KL_LOSS \
    actor_rollout_ref.actor.kl_loss_coef=$ACTOR_KL_LOSS_COEF \
    actor_rollout_ref.actor.kl_loss_type=$ACTOR_KL_LOSS_TYPE \
    actor_rollout_ref.actor.entropy_coeff=$ACTOR_ENTROPY_COEFF \
    actor_rollout_ref.actor.strategy=$ACTOR_STRATEGY \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=$ACTOR_USE_FSDP_PARAM_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$ACTOR_FSDP_CONFIG_PARAM_OFFLOAD \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$ACTOR_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ACTOR_ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE \
    actor_rollout_ref.rollout.disable_log_stats=False \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=bf16 \
    +actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    +critic.model.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.rollout.name=$ENGINE \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ACTOR_ROLLOUT_GPU_MEMORY_UTILIZATION \
    actor_rollout_ref.rollout.enable_chunked_prefill=$ACTOR_ROLLOUT_ENABLE_CHUNKED_PREFILL \
    actor_rollout_ref.rollout.enforce_eager=$ACTOR_ROLLOUT_ENFORCE_EAGER \
    actor_rollout_ref.rollout.free_cache_engine=$ACTOR_ROLLOUT_FREE_CACHE_ENGINE \
    actor_rollout_ref.rollout.n=$ACTOR_ROLLOUT_N \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$ACTOR_REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.ref.fsdp_config.param_offload=$ACTOR_REF_FSDP_CONFIG_PARAM_OFFLOAD \
    algorithm.use_kl_in_reward=False \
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
    custom_reward_function.path=$REWARD_FN_PATH \
    custom_reward_function.name=compute_score_from_data_source \
    +custom_reward_function.reward_kwargs.format_score=0.2 $@
