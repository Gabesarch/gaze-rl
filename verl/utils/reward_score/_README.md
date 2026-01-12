## Reward Routing & Extension Guide

This folder contains the reward implementations and the router used by VeRL RL training. Use this guide to add a new task/reward and wire it into the data loader and router safely.

### Existing structure
- `reward_router.py` – entrypoint used by the trainer; dispatches to task-specific handlers.
- `string_match.py` – counting/search string match (+format).
- `grounding_reward.py` – bbox IoU/F1/penalty (Perception-R1 style).
- `click_reward.py` – point-in-bbox for UI clicking.
- `r1_reward.py` – reference Perception-R1 rewards (class-aware detection, etc., not currently routed).
- `counting_grounding_search_reward.py` – legacy unified reward (not used; kept for reference).

### How routing works
1) The dataloader (`verl/utils/dataset/rl_dataset.py::__getitem__`) sets `extra_info["task_type"]` if absent by calling `infer_task_type`, which uses:
   - `extra_info["id"]` prefix (e.g., `tallyqa`, `objects365`, `groundui`, `mobile`, `web`, `desktop`, `pixelreasoner`, `visual`), or substrings `_grounding_`, `_counting_`.
   - Presence of `bbox_2d` in `reward_model.ground_truth` → grounding.
   - Image filename prefix as fallback.
   - Question keywords (`bbox`/`box` → grounding; `search/locate/find` → search; else counting).
2) `reward_router.compute_score_from_data_source` uses, in order:
   - `extra_info["task_type"]` if set.
   - `_TASK_TYPE_MAP` (by `data_source` string) as a fallback.
   - If still unknown, it calls `infer_task_type` again.
   - Final fallback is counting/string match.

### When adding a new task/reward
1) Implement the reward function
   - Create a new file (e.g., `new_task_reward.py`) with a `compute_score_from_data_source(...)` signature matching the others. Include a top-level `compute_score(...)` if helpful.
   - Keep the signature: `(data_source, solution_str, ground_truth, extra_info=None, format_score=0.5, **kwargs)` and return a float (0–1).
   - Parse `extra_info["images"]` for image paths if needed.
2) Add router entry
   - In `reward_router.py`, register the task type in `_HANDLERS`, e.g.,
     ```python
     from verl.utils.reward_score import new_task_reward
     _HANDLERS["newtask"] = new_task_reward.compute_score_from_data_source
     ```
   - If you can map by `data_source`, also add to `_TASK_TYPE_MAP`:
     ```python
     _TASK_TYPE_MAP["my_dataset_name"] = "newtask"
     ```
3) Update dataloader inference (ID prefix)
   - In `verl/utils/dataset/rl_dataset.py`, add your ID prefix to `_TASK_TYPE_BY_ID_PREFIX` (and, if needed, `_TASK_TYPE_BY_IMAGE_PREFIX`):
     ```python
     _TASK_TYPE_BY_ID_PREFIX["mydataset"] = "newtask"
     ```
   - Ensure your JSONL `extra_info["id"]` begins with that prefix (e.g., `mydataset_123...`).
4) (Optional) Update docs/tests
   - Add a brief note to this README describing the new task.
   - Extend `scripts/test_reward_routing.py` to sample and report your new task type (add prefix to the dataset or use `--samples-per-prefix` to see it).

### Environment flags (grounding/clicking)
- `CGS_QWEN_BBOX_NORMALIZED`: If truthy, treat predicted bbox coords in `[0, 1000]` as normalized (default off).
- `CGS_QWEN_POINT_NORMALIZED`: If truthy, treat predicted click points in `[0, 1000]` as normalized (default off).

### Input assumptions (current)
- Ground-truth `bbox_2d` is always absolute pixels.
- Predictions are absolute pixels unless the corresponding Qwen env var is enabled and all coords are in `[0, 1000]`.
- No implicit `[0, 1]` normalization is performed; values in `[0, 1]` are treated as absolute coordinates.
- When normalization is enabled, GT boxes are converted to 0-1000 using image size (rounded, clamped to [0, 1000]).
- Prediction/GT format is a JSON array of objects (not a single object).

### Reward behavior details
- Grounding (`grounding_reward.py`)
  - Parses predicted `bbox_2d` (absolute or `[0,1000]` normalized), GT `bbox_2d` (absolute).
  - Runs Hungarian matching with IoU >= 0.5; computes mean IoU of matches, F1, and miss penalty.
  - Component score = `1.0*mean_iou + 0.75*f1 - 0.5*miss_penalty`, clipped to `[0,1]`.
  - Final score = `format_score*format + (1-format_score)*component_score`.
- Clicking (`click_reward.py`)
  - Parses first predicted `point_2d` (absolute or `[0,1000]` normalized).
  - Uses the first GT bbox only; accuracy is `1.0` if point is inside bbox else `0.0`.
  - Final score = `format_score*format + (1-format_score)*accuracy`.

### Standalone rollout checkers
- `bbox_checker.py` (repo root): geometry-only bbox evaluation extracted from `grounding_reward.py`.
- `click_in_bbox.py` (repo root): geometry-only point-in-bbox checker extracted from `click_reward.py`.

### Common pitfalls to avoid
- Missing images in `extra_info`: grounding/clicking will fall back to format-only or 0 reward. The dataloader copies `row_dict["images"]` into `extra_info["images"]`; ensure your dataset provides images.
- Unknown `data_source`/ID prefix: will fall back to counting unless you wire the prefix into `_TASK_TYPE_BY_ID_PREFIX` or `_TASK_TYPE_MAP`.
- Reward signature mismatch: the router expects `compute_score_from_data_source` with the standard args; return a scalar float.

### Quick checklist for a new dataset
- Add ID prefix to `_TASK_TYPE_BY_ID_PREFIX` in `rl_dataset.py`.
- Add data_source (if applicable) to `_TASK_TYPE_MAP` in `reward_router.py`.
- Add handler to `_HANDLERS` if a new task type is introduced.
- Verify your JSONL rows include `extra_info["id"]` starting with your prefix and `images` when needed.
- Run `scripts/test_reward_routing.sh` to sanity-check routing and rewards (inspect `outputs/reward_routing_report.txt`).
