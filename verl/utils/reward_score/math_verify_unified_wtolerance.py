"""Reward helpers that combine <think>/<answer> formatting checks with Math-Verify."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Iterable

import sympy
from math_verify import parse, verify
from math_verify.errors import TimeoutException
from math_verify.grader import sympy_numeric_eq as mv_sympy_numeric_eq
from math_verify.parser import StringExtractionConfig
from sympy import Basic
from sympy.matrices import MatrixBase

__all__ = [
    "format_reward",
    "acc_reward",
    "compute_score",
    "compute_score_from_data_source",
]


_MAX_TEXT_LEN = 2000  # Bound extremely long answers/prompts to avoid expensive Sympy work
_PARSE_TIMEOUT = 1
_VERIFY_TIMEOUT = 1

_FORMAT_PATTERN = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>\s*\Z", re.DOTALL)
_ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_CHOICE_PREFIX_PATTERN = re.compile(r"^[A-Za-z][\.\)]\s*")


def _safe_truncate(text: Any, limit: int = 200) -> str:
    try:
        rendered = str(text)
    except Exception:
        rendered = "<unprintable>"
    if len(rendered) > limit:
        return rendered[: limit - 3] + "..."
    return rendered


def _log_timeout(context: str, truth: Any, pred: Any) -> None:
    truth_preview = _safe_truncate(truth)
    pred_preview = _safe_truncate(pred)
    print(f"[math_verify timeout] {context} | truth={truth_preview!r} | pred={pred_preview!r}")


def _is_single_letter_choice(text: str) -> bool:
    trimmed = text.strip()
    return len(trimmed) == 1 and trimmed.isalpha()


def _extract_answer(predict_str: str) -> str:
    answer_match = _ANSWER_PATTERN.search(predict_str)
    candidate = answer_match.group(1).strip() if answer_match else predict_str.strip()
    candidate = _CHOICE_PREFIX_PATTERN.sub("", candidate)
    return candidate


def _extract_tolerance(extra_info: Any) -> float | None:
    if not isinstance(extra_info, dict):
        return None
    tolerance = extra_info.get("tolerance")
    if tolerance is None:
        return None
    try:
        tolerance_value = float(tolerance)
    except (TypeError, ValueError):
        return None
    if tolerance_value < 0:
        return None
    return tolerance_value


def _extract_reward_type(extra_info: Any) -> str | None:
    if not isinstance(extra_info, dict):
        return None
    reward_type = extra_info.get("reward_type")
    if not isinstance(reward_type, str):
        return None
    reward_type = reward_type.strip().lower()
    if reward_type == "default" or not reward_type:
        return None
    return reward_type


def _string_match_reward(stripped_predicted: str, truth: str, **_: Any) -> float:
    return 1.0 if stripped_predicted == truth else 0.0


def _multiple_choice_reward(stripped_predicted: str, truth: str, **_: Any) -> float:
    try:
        gold_parsed = parse(
            truth, extraction_config=[StringExtractionConfig()], parsing_timeout=_PARSE_TIMEOUT
        )
        pred_parsed = parse(
            stripped_predicted,
            extraction_config=[StringExtractionConfig()],
            parsing_timeout=_PARSE_TIMEOUT,
        )
        gold_target = gold_parsed if gold_parsed else truth
        pred_target = pred_parsed if pred_parsed else stripped_predicted
        return (
            1.0
            if verify(gold_target, pred_target, timeout_seconds=_VERIFY_TIMEOUT)
            else 0.0
        )
    except TimeoutException:
        _log_timeout("multiple_choice", truth, stripped_predicted)
        return 0.0
    except Exception:
        return 1.0 if stripped_predicted == truth else 0.0


_NUMBER_LIST_DISCOUNT = 0.2  # Discount for partially correct permutations
_NUMBER_PATTERN = re.compile(r"-?\d+")


def _parse_number_list(text: str) -> list[int]:
    return [int(val) for val in _NUMBER_PATTERN.findall(text)]


def _number_list_reward(stripped_predicted: str, truth: str, **_: Any) -> float:
    gold_list = _parse_number_list(truth)
    pred_list = _parse_number_list(stripped_predicted)
    if not gold_list or not pred_list:
        return 0.0

    k = len(gold_list)
    if len(pred_list) != k:
        return 0.0
    if len(set(pred_list)) != k:
        return 0.0
    if sorted(pred_list) != sorted(gold_list):
        return 0.0
    if pred_list == gold_list:
        return 1.0

    correct_positions = sum(1 for gold, pred in zip(gold_list, pred_list) if gold == pred)
    return _NUMBER_LIST_DISCOUNT * (correct_positions / k)


def _normalize_web_action_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    return {str(key).upper(): value for key, value in payload.items()}


def _load_web_action_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        return _normalize_web_action_payload(payload)
    if not isinstance(payload, str):
        return {}

    payload = payload.strip()
    parsers = (json.loads, ast.literal_eval)
    for parser in parsers:
        try:
            parsed = parser(payload)
            return _normalize_web_action_payload(parsed)
        except Exception:
            continue
    return {}


def _web_action_values_match(gold_value: Any, pred_value: Any) -> bool:
    if isinstance(gold_value, (int, float)) and isinstance(pred_value, str):
        try:
            pred_as_number = float(pred_value)
            return float(gold_value) == pred_as_number
        except Exception:
            pass
    if isinstance(gold_value, str) and isinstance(pred_value, (int, float)):
        try:
            gold_as_number = float(gold_value)
            return gold_as_number == float(pred_value)
        except Exception:
            pass
    return str(gold_value).strip() == str(pred_value).strip()


def _web_action_reward(stripped_predicted: str, truth: str, **_: Any) -> float:
    gold_payload = _load_web_action_payload(truth)
    pred_payload = _load_web_action_payload(stripped_predicted)
    if not gold_payload or not pred_payload:
        return 0.0

    considered_keys: list[str] = []
    if "ACTION" in gold_payload:
        considered_keys.append("ACTION")

    mark_value = gold_payload.get("MARK")
    ignore_mark = mark_value == -1 or (isinstance(mark_value, str) and mark_value.strip() == "-1")
    if "MARK" in gold_payload and not ignore_mark:
        considered_keys.append("MARK")

    value_value = gold_payload.get("VALUE")
    ignore_value = value_value == "None" or value_value is None
    if isinstance(value_value, str) and value_value.strip().lower() == "none":
        ignore_value = True
    if "VALUE" in gold_payload and not ignore_value:
        considered_keys.append("VALUE")

    if not considered_keys:
        return 0.0

    weight = 1.0 / len(considered_keys)
    reward = 0.0
    for key in considered_keys:
        if key in pred_payload and _web_action_values_match(gold_payload.get(key), pred_payload.get(key)):
            reward += weight
    return reward


def _default_acc_reward(
    stripped_predicted: str, truth: str, use_boxed: bool = False, extra_info=None  # noqa: ARG001
) -> float:
    if stripped_predicted.strip().lower() == truth.strip().lower():
        return 1.0

    truth_for_parse = truth

    try:
        gold_parsed = parse(truth_for_parse, parsing_timeout=_PARSE_TIMEOUT)
        mcq_mode = False
        if not gold_parsed and _is_single_letter_choice(truth):
            gold_parsed = parse(
                truth,
                extraction_config=[StringExtractionConfig()],
                parsing_timeout=_PARSE_TIMEOUT,
            )
            mcq_mode = bool(gold_parsed)

        pred_parsed = parse(stripped_predicted, parsing_timeout=_PARSE_TIMEOUT)
        if not pred_parsed and mcq_mode:
            pred_parsed = parse(
                stripped_predicted,
                extraction_config=[StringExtractionConfig()],
                parsing_timeout=_PARSE_TIMEOUT,
            )

        gold_target = gold_parsed if gold_parsed else truth
        pred_target = pred_parsed if pred_parsed else stripped_predicted
    except Exception:
        gold_parsed = None
        pred_parsed = None
        gold_target = truth
        pred_target = stripped_predicted

    try:
        verified = verify(gold_target, pred_target, timeout_seconds=_VERIFY_TIMEOUT)
    except TimeoutException:
        _log_timeout("default_verify", truth, stripped_predicted)
        verified = False
    except Exception:
        verified = False

    if not verified:
        try:
            tolerance = _extract_tolerance(extra_info)
            if tolerance is not None and gold_parsed:
                pred_candidates: list[Basic | MatrixBase | str] = pred_parsed if pred_parsed else [stripped_predicted]
                if _compare_within_tolerance(gold_parsed, pred_candidates, tolerance):
                    verified = True
        except TimeoutException:
            _log_timeout("tolerance_verify", truth, stripped_predicted)
            verified = False
        except Exception:
            pass

    return 1.0 if verified else 0.0


def _sympy_numeric_eq_with_tolerance(
    a: Basic | MatrixBase | str | float,
    b: Basic | MatrixBase | str | float,
    float_rounding: int,
    numeric_precision: int,
    tol: float,
) -> bool:
    """Leverage math_verify comparison but allow relative tolerance when numbers parse."""
    try:
        a_f = float(a)
        b_f = float(b)
        diff = abs(a_f - b_f)
        if abs(a_f) <= 1e-12:
            if diff <= tol:
                return True
        elif diff <= tol * abs(a_f):
            return True
    except Exception:
        pass

    return mv_sympy_numeric_eq(a, b, float_rounding, numeric_precision)


def _coerce_to_sympy(expr: Basic | MatrixBase | str | float) -> Basic | MatrixBase | None:
    if isinstance(expr, (Basic, MatrixBase)):
        return expr
    try:
        return sympy.sympify(expr)
    except Exception:
        return None


def _compare_within_tolerance(
    gold_values: Iterable[Basic | MatrixBase],
    pred_values: Iterable[Basic | MatrixBase | str],
    tol: float,
    float_rounding: int = 6,
    numeric_precision: int = 15,
) -> bool:
    for gold in gold_values:
        gold_sympy = _coerce_to_sympy(gold)
        if gold_sympy is None:
            continue
        for pred in pred_values:
            pred_sympy = _coerce_to_sympy(pred)
            if pred_sympy is None:
                continue
            if _sympy_numeric_eq_with_tolerance(
                gold_sympy, pred_sympy, float_rounding, numeric_precision, tol
            ):
                return True
    return False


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
    if len(stripped_predicted) > _MAX_TEXT_LEN or len(truth) > _MAX_TEXT_LEN:
        if stripped_predicted == truth:
            return 1.0
        return 0.0

    reward_type = _extract_reward_type(extra_info)
    reward_handlers = {
        "string_match": _string_match_reward,
        "multiple_choice": _multiple_choice_reward,
        "number_list": _number_list_reward,
        "web_action": _web_action_reward,
    }
    handler = reward_handlers.get(reward_type)
    if handler:
        return handler(stripped_predicted, truth, extra_info=extra_info)

    return _default_acc_reward(stripped_predicted, truth, use_boxed=use_boxed, extra_info=extra_info)


def compute_score(
    predict_str: str,
    ground_truth: str,
    use_boxed: bool = False,
    format_score: float = 0.5,
    extra_info=None,
) -> dict[str, float]:
    accuracy = acc_reward(predict_str, ground_truth, use_boxed=use_boxed, extra_info=extra_info)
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

    return compute_score(solution_str, ground_truth, use_boxed=use_boxed, format_score=format_score, extra_info=extra_info)
