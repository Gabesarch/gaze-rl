import pytest

from verl.utils.reward_score import math_verify_reward_type_boxed as mvt


def _pred(answer: str) -> str:
    return f"<think>reason</think><answer>{answer}</answer>"


def test_format_reward_single_boxed():
    pred = _pred(r"\boxed{foo}")
    assert mvt.format_reward(pred, extra_info={"reward_type": "string_match"}) == 1.0


def test_format_reward_missing_boxed_half_credit():
    pred = _pred("foo")
    expected = 1.0 - mvt._FORMAT_BOXED_WEIGHT
    assert mvt.format_reward(pred, extra_info={"reward_type": "string_match"}) == expected


def test_format_reward_multiple_boxed_half_credit():
    pred = _pred(r"\boxed{foo} then \boxed{bar}")
    expected = 1.0 - mvt._FORMAT_BOXED_WEIGHT
    assert mvt.format_reward(pred, extra_info={"reward_type": "string_match"}) == expected


def test_format_reward_grounding_ignores_boxed_requirement():
    pred = _pred("[1,2,3]")
    assert mvt.format_reward(pred, extra_info={"reward_type": "grounding"}) == 1.0


def test_format_reward_unknown_type_defaults_to_full():
    pred = _pred("foo")
    assert mvt.format_reward(pred, extra_info={"reward_type": "unknown"}) == 1.0


def test_format_reward_missing_tags_is_zero():
    assert mvt.format_reward("foo", extra_info={"reward_type": "string_match"}) == 0.0


def test_format_reward_empty_answer_is_zero():
    pred = "<think>reason</think><answer>   </answer>"
    assert mvt.format_reward(pred, extra_info={"reward_type": "string_match"}) == 0.0


def test_acc_reward_uses_boxed_content():
    pred = _pred(r"\boxed{foo}")
    assert mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0


def test_acc_reward_strips_text_wrapper_in_boxed():
    pred = _pred(r"\boxed{\text{foo}}")
    assert mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0


def test_acc_reward_handles_boxed_whitespace():
    pred = _pred(r"\boxed { foo }")
    assert mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0


def test_acc_reward_handles_boxed_nested_braces():
    pred = _pred(r"\boxed{\frac{1}{2}}")
    assert mvt.acc_reward(pred, r"\frac{1}{2}", extra_info={"reward_type": "string_match"}) == 1.0


def test_acc_reward_text_wrapper_with_spaces():
    pred = _pred(r"\boxed{\text { foo }}")
    assert mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0


def test_acc_reward_uses_last_boxed_when_multiple():
    pred = _pred(r"\boxed{bar} and then \boxed{foo}")
    assert mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0


def test_acc_reward_falls_back_to_raw_when_no_boxed():
    pred = _pred("foo")
    assert mvt.acc_reward(pred, "foo", extra_info={"reward_type": "string_match"}) == 1.0


def test_acc_reward_mismatch_returns_zero():
    pred = _pred("foo")
    assert mvt.acc_reward(pred, "bar", extra_info={"reward_type": "string_match"}) == 0.0


def test_compute_score_combines_accuracy_and_format():
    pred = _pred("foo")
    result = mvt.compute_score(
        pred,
        "foo",
        extra_info={"reward_type": "string_match"},
        format_score=0.5,
    )
    assert result["accuracy"] == 1.0
    assert result["format"] == 1.0 - mvt._FORMAT_BOXED_WEIGHT
    assert result["score"] == pytest.approx(0.75)


def test_grounding_unboxes_for_accuracy(monkeypatch):
    seen = {}

    def fake_compute_score_accuracy(*, predict_str, **_):
        seen["predict_str"] = predict_str
        return 1.0

    monkeypatch.setattr(mvt.grounding_reward, "compute_score_accuracy", fake_compute_score_accuracy)
    pred = _pred(r"\boxed{[1,2,3]}")
    assert mvt.acc_reward(pred, "truth", extra_info={"reward_type": "grounding"}) == 1.0
    assert seen["predict_str"] == "[1,2,3]"


def test_clicking_unboxes_for_accuracy(monkeypatch):
    seen = {}

    def fake_compute_score_accuracy(*, predict_str, **_):
        seen["predict_str"] = predict_str
        return 1.0

    monkeypatch.setattr(mvt.click_reward, "compute_score_accuracy", fake_compute_score_accuracy)
    pred = _pred(r"\boxed{[4,5,6]}")
    assert mvt.acc_reward(pred, "truth", extra_info={"reward_type": "clicking"}) == 1.0
    assert seen["predict_str"] == "[4,5,6]"
