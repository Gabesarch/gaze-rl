## Reward Routing and Behavior Guide

This folder contains the reward implementations and the router used by VeRL RL training. It also includes the
"math_verify" reward function that selects a reward based on `extra_info["reward_type"]`.

### Entry points
- `reward_router.py` - Task router used by the trainer; dispatches by `task_type` or `data_source`.
- `math_verify_reward_type.py` - Reward selection by `extra_info["reward_type"]`; combines accuracy + format.

### Supported reward types (math_verify_reward_type.py)
`extra_info["reward_type"]` can be one of:
- `string_match` - exact normalized text match.
- `multiple_choice` - parses a single letter choice (A-Z) before matching.
- `number_list` - ordered list of integers; partial credit if permutation matches.
- `web_action` - compares JSON-like payloads for ACTION/MARK/VALUE keys.
- `numeric` - math_verify numeric parsing and verification (supports tolerance).
- `list_string_match` - matches against any item in a list-like ground truth.
- `counting` / `search` - aliases to `string_match`.
- `grounding` - bbox IoU/F1/penalty scoring.
- `clicking` - point-in-bbox scoring.

If `reward_type` is missing or unrecognized, it falls back to a math_verify-style default comparison.

### How routing works (reward_router.py)
1) The dataloader sets `extra_info["task_type"]` (based on ID prefix, bbox fields, or question text).
2) `reward_router.compute_score_from_data_source` uses `task_type` or a `data_source` mapping.
3) The router falls back to counting/string match when no task type is resolved.

### Normalization and bbox/point handling
- Ground-truth `bbox_2d` is assumed to be absolute pixels.
- Predictions are treated as absolute pixels by default. Values in `[0, 1]` are treated as tiny absolute coordinates (no implicit normalization).
- When `extra_info["normalize_bbox_to_1000"]` is true:
  - Predictions are assumed to be in 0-1000 normalized coordinates.
  - Ground-truth boxes are converted from absolute pixels to 0-1000 using image size (rounded, clamped to [0, 1000]).
  - Only the ground truth is converted; predictions are left as-is.
- Image size is read from `extra_info["image_sizes"]` or `extra_info["image_size"]`; if missing,
  image dimensions are loaded from `extra_info["images"]` paths.

Deprecated env vars (still honored for backward compatibility):
- `CGS_QWEN_BBOX_NORMALIZED`
- `CGS_QWEN_POINT_NORMALIZED`
Prefer `extra_info["normalize_bbox_to_1000"]` instead.

### Reward behavior details
- Format reward: requires `<think>...</think><answer>...</answer>` and a non-empty answer.
- Final score: `(1 - format_score) * accuracy + format_score * format` (default `format_score=0.5`).
- Grounding (`grounding_reward.py`):
  - Hungarian matching with IoU threshold (default 0.5).
  - Component score = `1.0*mean_iou + 0.75*f1 - 0.5*miss_penalty`, clipped to `[0, 1]`.
  - Optional overrides via `extra_info["grounding_component_weights"]` and `extra_info["iou_threshold"]`.
- Clicking (`click_reward.py`):
  - Uses the first predicted `point_2d` and the first GT bbox.
  - Accuracy is 1.0 if the point falls inside the bbox, else 0.0.

### Standalone rollout checkers
- `bbox_checker.py` (repo root): geometry-only bbox evaluation extracted from `grounding_reward.py`.
- `click_in_bbox.py` (repo root): geometry-only point-in-bbox checker extracted from `click_reward.py`.

### Common pitfalls to avoid
- Missing images or image sizes: grounding/clicking will fall back to format-only or 0 reward.
- Unknown `task_type`/`data_source`: falls back to counting/string match.
- Prediction/GT format is a JSON array of objects (not a single object).

### Quick checklist for a new dataset
- Add ID prefix to `_TASK_TYPE_BY_ID_PREFIX` in `rl_dataset.py`.
- Add `data_source` (if applicable) to `_TASK_TYPE_MAP` in `reward_router.py`.
- Add a handler to `_HANDLERS` if a new task type is introduced.
- Ensure JSONL rows include `extra_info["id"]` and `images` when needed.
