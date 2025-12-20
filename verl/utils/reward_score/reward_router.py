#!/usr/bin/env python3
"""Task router for RL rewards.

Delegates to task-specific reward modules while keeping the VeRL
custom_reward_function signature (`compute_score_from_data_source`).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

from verl.utils.reward_score import string_match
from verl.utils.reward_score import grounding_reward
from verl.utils.reward_score import click_reward

# Map known data sources to task types as a fallback when extra_info
# does not contain an explicit task_type.
_TASK_TYPE_MAP: Dict[str, str] = {
    # Counting / search (string match)
    "tallyqa": "counting",
    "oodvqa": "counting",
    "objects365_counting": "counting",
    "multihop": "counting",
    "pixmo": "counting",
    "pixelreasoner": "search",
    "visual": "search",
    # Grounding
    "refcocog": "grounding",
    "aerialvg": "grounding",
    "objects365_grounding": "grounding",
    "objects365": "grounding",
    # Clicking
    "groundui": "clicking",
    "osatlas": "clicking",
    "mobile": "clicking",
    "web": "clicking",
    "desktop": "clicking",
    "osatlas": "clicking",
}


def _string_match_score(
    predict_str: str,
    ground_truth: str,
    format_score: float,
    **kwargs,
) -> float:
    result = string_match.compute_score(
        predict_str=predict_str,
        ground_truth=ground_truth,
        format_score=format_score,
        **{k: v for k, v in kwargs.items() if k != "task_type"},
    )
    return float(result["score"])


Handler = Callable[..., float]


def _grounding_handler(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict],
    format_score: float,
    **kwargs,
) -> float:
    return grounding_reward.compute_score_from_data_source(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        format_score=format_score,
        **kwargs,
    )


def _clicking_handler(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict],
    format_score: float,
    **kwargs,
) -> float:
    return click_reward.compute_score_from_data_source(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        format_score=format_score,
        **kwargs,
    )


_HANDLERS: Dict[str, Handler] = {
    "counting": lambda ds, sol, gt, extra, fmt, **kw: _string_match_score(sol, gt, fmt),
    "search": lambda ds, sol, gt, extra, fmt, **kw: _string_match_score(sol, gt, fmt),
    "grounding": _grounding_handler,
    "clicking": _clicking_handler,
}


def _resolve_task_type(
    data_source: Optional[str],
    extra_info: Optional[Dict],
    reward_model: Optional[Dict] = None,
) -> str:
    if extra_info is not None:
        task_type = extra_info.get("task_type")
        if task_type:
            return str(task_type)
    if data_source and data_source in _TASK_TYPE_MAP:
        return _TASK_TYPE_MAP[data_source]
    # Fallback: reuse rl_dataset inference if available (id prefix / bbox / question keywords).
    try:
        from verl.utils.dataset.rl_dataset import infer_task_type as _infer

        inferred = _infer(data_source, extra_info, reward_model)
        if inferred:
            return str(inferred)
    except Exception:
        pass
    return "counting"


def compute_score_from_data_source(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict] = None,
    format_score: float = 0.5,
    **kwargs,
) -> float:
    """Entry point used by the trainer."""
    reward_model = kwargs.get("reward_model")
    task_type = _resolve_task_type(data_source, extra_info, reward_model)
    handler = _HANDLERS.get(task_type, _HANDLERS["counting"])
    return handler(data_source, solution_str, ground_truth, extra_info, format_score, **kwargs)
