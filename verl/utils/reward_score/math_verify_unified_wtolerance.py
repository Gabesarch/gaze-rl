"""Reward helpers that combine <think>/<answer> formatting checks with Math-Verify."""

from __future__ import annotations

import ast
import re
from typing import Any, Iterable

import sympy
from math_verify import parse, verify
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


_FORMAT_PATTERN = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>\s*\Z", re.DOTALL)
_ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_CHOICE_PREFIX_PATTERN = re.compile(r"^[A-Za-z][\.\)]\s*")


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
    if stripped_predicted == truth:
        return 1.0

    truth_for_parse = truth

    try:
        gold_parsed = parse(truth_for_parse)
        mcq_mode = False
        if not gold_parsed and _is_single_letter_choice(truth):
            gold_parsed = parse(truth, extraction_config=[StringExtractionConfig()])
            mcq_mode = bool(gold_parsed)

        pred_parsed = parse(stripped_predicted)
        if not pred_parsed and mcq_mode:
            pred_parsed = parse(stripped_predicted, extraction_config=[StringExtractionConfig()])

        gold_target = gold_parsed if gold_parsed else truth
        pred_target = pred_parsed if pred_parsed else stripped_predicted
    except Exception:
        gold_parsed = None
        pred_parsed = None
        gold_target = truth
        pred_target = stripped_predicted

    try:
        verified = verify(gold_target, pred_target)
    except Exception:
        verified = False

    if not verified:
        try:
            tolerance = _extract_tolerance(extra_info)
            if tolerance is not None and gold_parsed:
                pred_candidates: list[Basic | MatrixBase | str] = pred_parsed if pred_parsed else [stripped_predicted]
                if _compare_within_tolerance(gold_parsed, pred_candidates, tolerance):
                    verified = True
        except Exception:
            pass

    return 1.0 if verified else 0.0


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
