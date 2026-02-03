"""Quick smoke tests for math_verify_reward_type_boxed without pytest."""

from verl.utils.reward_score import math_verify_reward_type_boxed as mvt


def _pred(answer: str) -> str:
    return f"<think>reason</think><answer>{answer}</answer>"


def _approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def _check(label: str, cond: bool) -> None:
    if not cond:
        raise AssertionError(label)


def run() -> None:
    expected = 1.0 - mvt._FORMAT_BOXED_WEIGHT

    pred = _pred(r"\\boxed{foo}")
    _check("format single boxed", mvt.format_reward(pred, extra_info={"reward_type": "string_match"}) == 1.0)

    pred = _pred("foo")
    _check("format missing boxed", mvt.format_reward(pred, extra_info={"reward_type": "string_match"}) == expected)

    pred = _pred(r"\\boxed{foo} then \\boxed{bar}")
    _check("format multiple boxed", mvt.format_reward(pred, extra_info={"reward_type": "string_match"}) == expected)

    pred = _pred("[1,2,3]")
    _check("format grounding", mvt.format_reward(pred, extra_info={"reward_type": "grounding"}) == 1.0)

    pred = _pred("foo")
    _check("format unknown reward_type", mvt.format_reward(pred, extra_info={"reward_type": "unknown"}) == 1.0)

    _check("format missing tags", mvt.format_reward("foo", extra_info={"reward_type": "string_match"}) == 0.0)

    pred = "<think>reason</think><answer>   </answer>"
    _check("format empty answer", mvt.format_reward(pred, extra_info={"reward_type": "string_match"}) == 0.0)

    pred = _pred(r"\\boxed{foo}")
    _check("acc boxed", mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0)

    pred = _pred(r"\\boxed{bar} and then \\boxed{foo}")
    _check("acc last boxed", mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0)

    pred = _pred("foo")
    _check("acc raw fallback", mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0)

    pred = _pred("foo")
    _check("acc mismatch", mvt.acc_reward(pred, "bar", extra_info={"reward_type": "string_match"}) == 0.0)

    pred = _pred(r"\\boxed{\\text{foo}}")
    _check("acc text wrapper", mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0)

    pred = _pred(r"\\boxed { foo }")
    _check("acc boxed whitespace", mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0)

    pred = _pred(r"\\boxed{\\frac{1}{2}}")
    _check("acc boxed nested braces", mvt.acc_reward(pred, r"\\frac{1}{2}", extra_info={"reward_type": "string_match"}) == 1.0)

    pred = _pred(r"\\boxed{\\text { foo }}")
    _check("acc text wrapper whitespace", mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0)

    pred = _pred("foo")
    result = mvt.compute_score(
        pred,
        "foo",
        extra_info={"reward_type": "string_match"},
        format_score=0.5,
    )
    _check("compute accuracy", result["accuracy"] == 1.0)
    _check("compute format", result["format"] == expected)
    _check("compute score", _approx(result["score"], 0.75))

    seen = {}
    orig_ground = mvt.grounding_reward.compute_score_accuracy

    def fake_ground(*, predict_str, **_):
        seen["predict_str"] = predict_str
        return 1.0

    mvt.grounding_reward.compute_score_accuracy = fake_ground
    try:
        pred = _pred(r"\\boxed{[1,2,3]}")
        _check("grounding acc", mvt.acc_reward(pred, "truth", extra_info={"reward_type": "grounding"}) == 1.0)
        _check("grounding unbox", seen.get("predict_str") == "[1,2,3]")
    finally:
        mvt.grounding_reward.compute_score_accuracy = orig_ground

    seen = {}
    orig_click = mvt.click_reward.compute_score_accuracy

    def fake_click(*, predict_str, **_):
        seen["predict_str"] = predict_str
        return 1.0

    mvt.click_reward.compute_score_accuracy = fake_click
    try:
        pred = _pred(r"\\boxed{[4,5,6]}")
        _check("clicking acc", mvt.acc_reward(pred, "truth", extra_info={"reward_type": "clicking"}) == 1.0)
        _check("clicking unbox", seen.get("predict_str") == "[4,5,6]")
    finally:
        mvt.click_reward.compute_score_accuracy = orig_click


if __name__ == "__main__":
    run()
    print("smoke tests: OK")
