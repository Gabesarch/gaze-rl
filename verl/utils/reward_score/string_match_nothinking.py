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

"""String match reward that treats the full generation as the answer."""

from __future__ import annotations

import re

__all__ = [
    "format_reward",
    "acc_reward",
    "compute_score",
    "compute_score_from_data_source",
]


def _strip_string(text: str | None) -> str:
    if text is None:
        return ""

    text = text.replace("\n", " ").replace("\t", " ")
    text = text.replace("−", "-")
    text = text.replace("–", "-")
    text = text.replace("—", "-")

    for token in ("$", "£", "€", "¥", "%", "‰", ",", "\\", "°"):
        text = text.replace(token, "")

    text = text.strip()
    if text.lower().startswith("answer:"):
        text = text[7:].strip()
    if text.lower().startswith("final answer:"):
        text = text[13:].strip()

    text = text.strip("'\"")
    if text.endswith("."):
        text = text[:-1]
    text = text.strip()

    text = re.sub(r"\s+", " ", text)
    text = text.lower()

    return text


def format_reward(predict_str: str) -> float:
    """Retained for API compatibility; always returns 1 when content is non-empty."""
    return 1.0 if _strip_string(predict_str) else 0.0


def acc_reward(predict_str: str, ground_truth: str, use_boxed: bool = True) -> float:  # noqa: ARG001
    predicted = _strip_string(predict_str)
    truth = _strip_string(ground_truth)

    if not predicted and not truth:
        return 0.0

    if predicted != truth:
        number_pattern = re.compile(r"[-+]?\d+(?:\.\d+)?")
        pred_numbers = number_pattern.findall(predicted)
        truth_numbers = number_pattern.findall(truth)
        if pred_numbers and truth_numbers and pred_numbers == truth_numbers:
            return 1.0

    return 1.0 if predicted == truth else 0.0


def compute_score(
    predict_str: str,
    ground_truth: str,
    use_boxed: bool = True,
    format_score: float = 0.0,
) -> dict[str, float]:
    """Score based on accuracy of the full prediction string (formatting optional)."""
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
    format_score: float = 0.0,
    **_: dict,
) -> dict[str, float]:
    """Adapter for custom_reward_function configs that expect default signature."""

    return compute_score(solution_str, ground_truth, use_boxed=use_boxed, format_score=format_score)
