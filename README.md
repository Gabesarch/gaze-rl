# Reason-VLM Project Guide

This guide covers the three coordinated repositories we maintain for reasoning-centric vision-language model work:

- `reason-vlm-eval/` – evaluation harness (forked from `lmms-eval`) for benchmarking checkpoints.
- `reason-vlm-sft/` – supervised fine-tuning stack (forked from `LLaMA-Factory`).
- `reason-vlm-rl/` – reinforcement learning stack (forked from `veRL`).

The repositories live side by side and share a single Python environment plus common caches on shared storage.

---

## Quick Start

### Prerequisites
- Linux with CUDA-capable GPUs (tested on Princeton Della cluster).
- Python 3.10 (3.9 works but 3.10 recommended).
- Git, Conda/Miniconda.

### Clone Repositories
```bash
git clone git@github.com:Gabesarch/reason-vlm-eval.git
git clone git@github.com:Gabesarch/reason-vlm-sft.git
git clone git@github.com:Gabesarch/reason-vlm-rl.git
```

### Create / Update Conda Environment
We use a single environment for all three repos.
```bash
conda create -n reason-vlm python=3.10 -y
conda activate reason-vlm
pip install uv

# reason-vlm-eval (lmms-eval fork)
cd reason-vlm-eval
uv pip install -e .
cd ..

# reason-vlm-sft (LLaMA-Factory fork)
cd reason-vlm-sft
uv pip install -e .
cd ..

# reason-vlm-rl (veRL fork)
cd reason-vlm-rl
pip install --no-deps -e .
pip install --no-cache-dir math-verify[antlr4_13_2] antlr4-python3-runtime==4.9.3 latex2sympy2
cd ..

# Shared packages / overrides
pip install git+https://github.com/huggingface/transformers
uv pip install vllm --torch-backend=auto
uv pip install flash-attn --no-build-isolation
uv pip install deepspeed qwen-vl-utils==0.0.14 mathruler
uv pip install math-verify
```
Re-run the `uv pip install -e .` commands after pulling repo changes that modify dependencies.

### Environment & Paths - Important!
Set project-specific paths in `set_paths.sh` for each repo and should be edited for your account. Revise `set_paths.sh.example`. Then run:

```bash
cp set_paths.sh.example reason-vlm-eval/set_paths.sh
cp set_paths.sh.example reason-vlm-sft/set_paths.sh
cp set_paths.sh.example reason-vlm-rl/set_paths.sh
```

---

## Repository Map & Key Directories

- **reason-vlm-sft**
  - `examples/data_preprocessing/` – download and prepare supervised datasets (FineVision, etc.).
  - `examples/data_gen/` – reasoning data generation, rollout judging, formatting, visualization.
  - `examples/train_*.sh` and `examples/della/*train*.sh` – entrypoints for LLaMA-Factory SFT jobs.
  - `data/dataset_info.json` – registry of curated datasets available to LLaMA-Factory configs.
  - `grounded-rl/` – shared components used when RL consumes SFT utilities.
- **reason-vlm-rl**
  - `examples/run_grpo_*.sh` – GRPO training launchers for various base models.
  - `verl/trainer/config/` – YAML configs controlling PPO/GRPO training.
  - `verl/utils/dataset/` – dataset adapters used by RL training loops.
- **reason-vlm-eval**
  - `examples/` – evaluation runners (single checkpoint, arrays, model/dataset pre-download).
  - `lmms_eval/tasks/` – task definitions (YAML + utilities) for ChartQA, AI2D, CharXiv, MMStar, Hallusion Bench, etc. Each type of model (qwen zero shot, cot, direct answer, and reasoning) should have its own yaml file, each with a seperate task name.
  - `lmms_eval/models/` – model wrappers (simple vs chat) for VLLM and HF inference backends.
  - `lmms_eval/evaluator.py` – main entrypoint powering `examples/della/*.sh`.
  - `lmms_eval/loggers/` – lightweight logging (JSON outputs, Weights & Biases integration).

---

## Core Workflows

### 1. Supervised Fine-Tuning (reason-vlm-sft)

1. **Prepare Base Datasets**
   - Use `examples/data_preprocessing/download_and_format_fine_vision_subset.py` to cache the FineVision subsets referenced in configs.
   - `examples/data_preprocessing/format_subset.sh` orchestrates download + formatting (tweak env vars at top).
   - Add new dataset entries to `data/dataset_info.json`; each entry describes train/val paths, prompt templates, and modality flags.

2. **Generate Reasoning Rollouts**
   - Run seed rollouts with VLLM: `examples/data_gen/generate_rollouts_vllm.py` (Python) or `run_rollouts_qwen3vl_vllm.sh`, `run_rollouts_internVL3_5_vllm.sh` (shell wrappers).
   - Judge trajectories: `examples/data_gen/evaluate_rollouts_vllm.py` plus helpers `evaluate_rollouts.sh` / `evaluate_rollouts_arguments.sh` for batch SLURM jobs.
   - Filter & format accepted reasoning chains into ShareGPT-style JSONL: `examples/data_gen/format_judged_rollouts_sharegpt.py` or the convenience wrapper `run_format_sharegpt.sh`.
   - Visualization/debugging tools: `visualize_judged_rollouts.py`, `sample_rollouts_html.py`, and `visualize_rollouts*.sh` scripts.

3. **Train with LLaMA-Factory**
   - Base scripts: `examples/train_qwen2_5_vl_sft.sh`, `examples/train_sft.sh` (single-node); Della-ready variants live under `examples/della/` (e.g., `train_qwen2_5_vl_sft_della.sh`, `train_sft.sh`).
   - Hyperparameters w/ YAML: `examples/qwen2vl_full_sft.yaml` (template for Qwen2.5-VL SFT). Update dataset references after editing `dataset_info.json`.
   - Multi-stage or custom setups can be generated via `examples/generate_yaml.py`.
   - Logs & checkpoints default to `$ROOT_PATH/reason_vlm_datasets/checkpoints/sft/...`; adjust inside the launch script as needed.

4. **Evaluate SFT Checkpoints**
   - After training, point `reason-vlm-eval/examples/submit_eval_array.sh` at the checkpoint directory containing `step_*` folders.
   - Use `eval_checkpoints_array.sbatch` as the SLURM template; customize task list via YAMLs in `lmms_eval/tasks/`.
   - For quick smoke tests, run `examples/eval_zero_shot_model.sh` with one `MODEL_PATH`.

### 2. Reinforcement Learning (reason-vlm-rl)

1. **Stage Dependencies & Data**
   - Data should be generated from `examples/data_preprocessing/download_and_format_fine_vision_subset.py` (same as SFT)

2. **Configure Training**
   - Entry scripts: `examples/run_grpo_qwen2_5.sh`, `run_grpo_geo3k_qwen2_5_vl-7b.sh`.
   - Adjust hyperparameters via YAMLs in `verl/trainer/config/`
   - Core trainer code: `verl/trainer/main_ppo.py`, `verl/trainer/ppo/ray_trainer.py`, and utilities under `verl/utils/` (dataset | vision | logging).

3. **Evaluate RL Checkpoints**
    - TODO

### 3. Evaluation (reason-vlm-eval)

1. **Configure Models & Tasks**
   - Model wrappers live in `lmms_eval/models/{simple,chat}/`. Choose the wrapper that matches your inference backend (VLLM, Transformers, HuggingFace Accelerate).
   - Task definitions in `lmms_eval/tasks/<domain>/*.yaml` describe prompts, metrics, and dataset splits. Duplicate a YAML to introduce variations (e.g., CoT vs direct response). Each type of model (qwen zero shot, cot, direct answer, and reasoning) should have its own yaml file, each with a seperate task name.

2. **Run Single Evaluation**
   - `examples/eval_zero_shot_model.sh` runs a single checkpoint with chain-of-thought prompts.
   - Output artifacts land in `$ROOT_PATH/lmms_eval/<run-name>/` (JSONL samples + aggregate JSON results).

3. **Batch Evaluate Checkpoints**
   - `examples/submit_eval_array.sh` + `eval_checkpoints_array.sbatch` iterate through a checkpoint directory; pass a glob such as `$CKPT_DIR/step_*`.
   - `examples/run_submit_eval_array_template.sh` fills in template variables (model name, tasks, partition) to reduce manual editing.

4. **Inspect Results**
   - `examples/compare_eval_runs.py` compares multiple evaluation runs and prints deltas.
   - `examples/compare_eval_runs.sh` supplies a SLURM wrapper for the Python script.
   - `lmms_eval/loggers/evaluation_tracker.py` tracks progress; `lmms_eval/loggers/wandb_logger.py` handles WANDB when online mode is enabled.

5. **Model/Dataset Pre-Download**
   - `examples/pre_download_model.sh` & `pre_download_dataset.sh` cache assets prior to evaluation jobs, minimizing repeated downloads on compute nodes.
   - Use `examples/lla/pre_download.sh` (root repo) for combined assets.

---

## Data Generation & Analysis Utilities

- `reason-vlm-sft/examples/data_gen/visualize_rollouts.sh` – render judged rollouts into HTML snapshots.
- `reason-vlm-sft/examples/data_gen/visualize_rollouts.sh` – SLURM-compatible visualization pipeline.
- `reason-vlm-sft/examples/data_gen/visualize_rollouts.py` – underlying renderer for ShareGPT JSONL inputs.
- `reason-vlm-sft/examples/sample_rollouts_html.py` – random HTML sampling for QA.
- `reason-vlm-sft/examples/data_gen/data_gen_rollouts_*.sh` – baked configurations for different base models (Qwen2.5-VL, Qwen3-VL, InternVL3.5).
- `VLM-search/scripts/format_data/*.py` (external repo) – deduplicate gaze fixations, merge splits, analyze rollout fixations.
- `reason-vlm-sft/grounded-rl/src/vlmsearch/reward_funcs/judge.py` – reward model logic used during rollout filtering.

---

## Running on Della (SLURM)

1. **Load Modules & Environment**
   - Use the shared Conda env (`conda activate reason-vlm`) inside job scripts.
   - Source `set_paths.sh` plus any project-specific exports.

2. **Submit Jobs**
   - Training: `sbatch reason-vlm-sft/examples/train_sft.sh` (edit account, partition, nodes, time at top of file).
   - RL: `sbatch reason-vlm-rl/examples/run_grpo_qwen2_5.sh` (tunes GPU count, memory, `HF_HOME`, etc.).
   - Evaluation: `sbatch reason-vlm-eval/examples/submit_eval_array.sh` (wraps multiple evaluations) or run single-job scripts directly.

3. **Logs & Debugging**
   - SLURM logs default to `/scratch/gpfs/ZHUANGL/gs1693/slurm/{output,error}/` with job-specific filenames; tail them for progress.
   - VLLM logs from rollouts store under `$ROOT_PATH/vllm_logs/` (see `vllm_logfile_*.txt`).
   - For repeated failures due to missing assets, run the appropriate `pre_download_*.sh` script interactively first.

---

## Troubleshooting Notes

- **HF offline cache misses** – confirm `HF_HOME`, `TRANSFORMERS_CACHE`, and `HF_DATASETS_CACHE` are writable and populated. Use the pre-download scripts to seed caches before launching jobs.
- **WANDB offline runs** – launch jobs with `WANDB_MODE=offline` and sync afterwards via `reason-vlm/sync_wandb.sh`.
- **VLLM CUDA OOM** – lower `max_seq_len` or `tensor_parallel_size` in rollout scripts; adjust `--gpu-memory-utilization` inside `run_rollouts_*.sh`.



## Base Model

```bash

# [notice] check you vllm version before using bee >= 0.11.1
# [notice] molmo needs special dev ver. at github [https://github.com/vllm-project/vllm/pull/30997] vllm or a high ver vllm: >= 0.15.0 (easier to install since it's already compiled!)
# [notice] molmo & bee has chat_template fix to fit in verl. please download it at qunwang13/*

conda create -n reason-vlm-base python=3.10 -y
conda activate reason-vlm-base
module load cudatoolkit/12.8 # ensure nvcc -> 12.8
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
pip install vllm==0.11.1
pip install vllm==0.12.0
pip install vllm==0.15.1
# chose the right vllm ver.
# vllm >= 0.12.0 needs patch in verl which has been merged in latest main branch
# vllm >= 0.15.0 molmo2
# vllm >= 0.11.1 bee
cd reason-vlm-rl
pip install -e "."
pip install deepspeed qwen-vl-utils==0.0.14 mathruler math_verify nltk langdetect
MAX_JOBS=64 python -m pip -v install flash-attn --no-build-isolation --no-cache-dir
pip uninstall uvloop
# or from wheel which exists for such setting. but with MAX_JOBS=64, I think is pretty fast 

git checkout feature/base
```

when get
> (WorkerDict pid=197964) Only support config type of {'deepseek_v3', 'gemma3_text', 'qwen3_vl_moe', 'qwen2_moe', 'seed_oss', 'qwen2_5_vl', 'qwen3_vl', 'qwen3', 'llama', 'minicpmv', 'qwen2', 'qwen3_moe', 'minicpmo', 'mistral', 'apertus', 'glm4v', 'qwen2_vl'}, but got Bee. MFU will always be zero.

it means verl dont have the data to compute the FLOPs if the new base model.

When get 
> TypeError: cannot inherit from both a TypedDict type and a non-TypedDict base class

disable the filter. not sure why but seems to releate to python itself and muitiprocessing when filter overlong with multiprocessing