# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""String match + MathRuler reward with <think>/<answer> format checking."""

from __future__ import annotations

import ast
import re
from typing import List, Optional

from mathruler.grader import grade_answer

__all__ = [
    "format_reward",
    "acc_reward",
    "compute_score",
    "compute_score_from_data_source",
]


_FORMAT_PATTERN = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>\s*\Z", re.DOTALL)
_ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _extract_answer(predict_str: str) -> str:
    answer_match = _ANSWER_PATTERN.search(predict_str)
    candidate = answer_match.group(1).strip() if answer_match else predict_str.strip()
    return candidate


def _try_parse_list_like(text: str) -> Optional[List[str]]:
    text = text.strip()
    if not text:
        return None

    try:
        candidate = text
        if not (text.startswith("[") and text.endswith("]")):
            candidate = f"[{text}]"
        val = ast.literal_eval(candidate)
        if isinstance(val, (list, tuple)):
            return [str(x).strip() for x in val]
    except Exception:
        pass

    if text.startswith("[") and text.endswith("]"):
        text_inner = text[1:-1].strip()
    else:
        text_inner = text

    if "," not in text_inner:
        return None

    raw_items = [item.strip() for item in text_inner.split(",")]
    items: List[str] = []
    for item in raw_items:
        if not item:
            continue
        if len(item) >= 2 and item[0] == item[-1] and item[0] in ("'", '"'):
            item = item[1:-1]
        items.append(item)

    return items or None


def _list_match(answer: str, ground_truth: str) -> bool:
    ground_truth_list = _try_parse_list_like(ground_truth)
    if ground_truth_list is None:
        return False
    answer_list = _try_parse_list_like(answer)
    if answer_list is None:
        return False
    if len(ground_truth_list) != len(answer_list):
        return False
    return all(g == a for g, a in zip(ground_truth_list, answer_list))


def format_reward(predict_str: str) -> float:
    if not predict_str:
        return 0.0

    if not re.fullmatch(_FORMAT_PATTERN, predict_str):
        return 0.0

    answer_text = _extract_answer(predict_str).strip()
    return 1.0 if answer_text else 0.0


def acc_reward(predict_str: str, ground_truth: str, use_boxed: bool = False, extra_info=None) -> float:  # noqa: ARG001
    raw_predicted = _extract_answer(predict_str)
    stripped_predicted = raw_predicted.strip()
    if not stripped_predicted:
        return 0.0

    truth = ground_truth.strip()
    if not truth:
        return 0.0

    if stripped_predicted == truth:
        return 1.0

    if _list_match(stripped_predicted, truth):
        return 1.0

    try:
        return 1.0 if grade_answer(stripped_predicted, truth) else 0.0
    except Exception:
        return 0.0


def compute_score(
    predict_str: str,
    ground_truth: str,
    use_boxed: bool = False,
    format_score: float = 0.5,
    extra_info=None,  # noqa: ARG001
) -> dict[str, float]:
    predict_str = str(predict_str)
    ground_truth = str(ground_truth)
    accuracy = acc_reward(predict_str, ground_truth, use_boxed=use_boxed)
    formatting = format_reward(predict_str)
    score = (1.0 - format_score) * accuracy + format_score * formatting
    return {
        "score": score,
        "accuracy": accuracy,
        "format": formatting,
    }


def compute_score_from_data_source(
    data_source: str,  # noqa: ARG001
    solution_str: str,
    ground_truth: str,
    extra_info=None,  # noqa: ARG001
    use_boxed: bool = False,
    format_score: float = 0.5,
    **_: dict,
) -> dict[str, float]:
    """Adapter for custom_reward_function configs that expect default signature."""

    return compute_score(solution_str, ground_truth, use_boxed=use_boxed, format_score=format_score)
