#!/usr/bin/env python3
"""Manual reward sanity checks for grounding and clicking.

Edit the CONFIG block or pass CLI args to try different predictions/ground truth.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path
from typing import Optional, Tuple


def _bootstrap_reward_modules():
    """Load reward modules without importing the full verl package (ray dependency)."""
    if (
        "verl.utils.reward_score.grounding_reward" in sys.modules
        and "verl.utils.reward_score.click_reward" in sys.modules
    ):
        return (
            sys.modules["verl.utils.reward_score.click_reward"],
            sys.modules["verl.utils.reward_score.grounding_reward"],
        )

    root = Path(__file__).resolve().parents[3]
    reward_dir = root / "verl" / "utils" / "reward_score"

    def _ensure_pkg(name: str, path: Path) -> types.ModuleType:
        module = sys.modules.get(name)
        if module is None:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
        return module

    _ensure_pkg("verl", root / "verl")
    _ensure_pkg("verl.utils", root / "verl" / "utils")
    _ensure_pkg("verl.utils.reward_score", reward_dir)

    def _load(name: str, path: Path) -> types.ModuleType:
        module = sys.modules.get(name)
        if module is not None:
            return module
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {name} from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    _load("verl.utils.reward_score.string_match", reward_dir / "string_match.py")
    grounding_reward = _load("verl.utils.reward_score.grounding_reward", reward_dir / "grounding_reward.py")
    click_reward = _load("verl.utils.reward_score.click_reward", reward_dir / "click_reward.py")
    return click_reward, grounding_reward


click_reward, grounding_reward = _bootstrap_reward_modules()


CONFIG = {
    # Modes: "grounding", "clicking", or "both"
    "mode": "both",
    # Grounding JSON arrays (bbox_2d expected)
    "predict_grounding": '[{"bbox_2d": [100, 150, 200, 250], "label": "cat"}]',
    "gt_grounding": '[{"bbox_2d": [90, 140, 210, 260], "label": "cat"}]',
    # Clicking JSON arrays (point_2d expected) + GT bbox
    "predict_click": '[{"point_2d": [150, 200]}]',
    "gt_click": '[{"bbox_2d": [90, 140, 210, 260]}]',
    # Image size or image path (size is preferred for quick edits)
    "image_size": (640, 480),
    "image_path": None,
    # Use 0-1000 normalized coords for predictions and convert GT to 0-1000
    "normalize_bbox_to_1000": False,
    # Format score weight (format is 0 unless you include <think>/<answer> tags)
    "format_score": 0.2,
}

CASES = [
    {
        "name": "abs_grounding_hit",
        "mode": "grounding",
        "predict_grounding": '[{"bbox_2d": [100, 150, 200, 250], "label": "cat"}]',
        "gt_grounding": '[{"bbox_2d": [90, 140, 210, 260], "label": "cat"}]',
        "image_size": (640, 480),
        "normalize_bbox_to_1000": False,
    },
    {
        "name": "abs_grounding_miss",
        "mode": "grounding",
        "predict_grounding": '[{"bbox_2d": [100, 150, 200, 250], "label": "cat"}]',
        "gt_grounding": '[{"bbox_2d": [320, 240, 400, 320], "label": "cat"}]',
        "image_size": (640, 480),
        "normalize_bbox_to_1000": False,
    },
    {
        "name": "norm1000_grounding_hit",
        "mode": "grounding",
        "predict_grounding": '[{"bbox_2d": [900, 900, 1000, 1000], "label": "corner"}]',
        "gt_grounding": '[{"bbox_2d": [576, 432, 640, 480], "label": "corner"}]',
        "image_size": (640, 480),
        "normalize_bbox_to_1000": True,
    },
    {
        "name": "norm1000_grounding_miss",
        "mode": "grounding",
        "predict_grounding": '[{"bbox_2d": [100, 100, 200, 200], "label": "corner"}]',
        "gt_grounding": '[{"bbox_2d": [576, 432, 640, 480], "label": "corner"}]',
        "image_size": (640, 480),
        "normalize_bbox_to_1000": True,
    },
    {
        "name": "abs_click_hit",
        "mode": "clicking",
        "predict_click": '[{"point_2d": [120, 180]}]',
        "gt_click": '[{"bbox_2d": [100, 150, 200, 250]}]',
        "image_size": (640, 480),
        "normalize_bbox_to_1000": False,
    },
    {
        "name": "abs_click_miss",
        "mode": "clicking",
        "predict_click": '[{"point_2d": [10, 10]}]',
        "gt_click": '[{"bbox_2d": [100, 150, 200, 250]}]',
        "image_size": (640, 480),
        "normalize_bbox_to_1000": False,
    },
    {
        "name": "norm1000_click_hit",
        "mode": "clicking",
        "predict_click": '[{"point_2d": [950, 950]}]',
        "gt_click": '[{"bbox_2d": [576, 432, 640, 480]}]',
        "image_size": (640, 480),
        "normalize_bbox_to_1000": True,
    },
    {
        "name": "norm1000_click_miss",
        "mode": "clicking",
        "predict_click": '[{"point_2d": [100, 100]}]',
        "gt_click": '[{"bbox_2d": [576, 432, 640, 480]}]',
        "image_size": (640, 480),
        "normalize_bbox_to_1000": True,
    },
]


def _parse_image_size(value: str) -> Tuple[int, int]:
    cleaned = value.lower().replace("x", ",").replace(" ", ",")
    parts = [part for part in cleaned.split(",") if part]
    if len(parts) != 2:
        raise ValueError("image_size must look like '640,480' or '640x480'")
    return int(float(parts[0])), int(float(parts[1]))


def _resolve_image_size(arg_value: Optional[str], config_value: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if arg_value:
        return _parse_image_size(arg_value)
    return config_value


def _print_section(title: str) -> None:
    print("\n" + "=" * 8 + f" {title} " + "=" * 8)


def _print_case_header(name: str) -> None:
    print("\n" + "-" * 8 + f" Case: {name} " + "-" * 8)


def _list_cases() -> None:
    print("Available cases:")
    for case in CASES:
        print(f"- {case['name']}")


def _select_cases(names: list[str] | None) -> list[dict]:
    if not names:
        return []
    selected = []
    missing = []
    for name in names:
        match = next((case for case in CASES if case["name"] == name), None)
        if match is None:
            missing.append(name)
        else:
            selected.append(match)
    if missing:
        raise ValueError(f"Unknown case(s): {', '.join(missing)}")
    return selected


def _run_grounding(
    predict_str: str,
    ground_truth: str,
    image_path: Optional[str],
    image_size: Optional[Tuple[int, int]],
    normalize_bbox_to_1000: bool,
    format_score: float,
) -> None:
    _print_section("Grounding")
    img_width = image_size[0] if image_size else None
    img_height = image_size[1] if image_size else None
    raw_gt_items = grounding_reward.parse_ground_truth_items(ground_truth)
    pred_items = grounding_reward.parse_prediction_items(
        predict_str,
        image_path,
        image_size=image_size,
        assume_qwen_normalized=normalize_bbox_to_1000,
    )
    gt_items = grounding_reward.parse_ground_truth_items(
        ground_truth,
        img_width=img_width,
        img_height=img_height,
        assume_qwen_normalized=normalize_bbox_to_1000,
    )
    print(f"normalize_bbox_to_1000={normalize_bbox_to_1000}")
    print(f"image_size={image_size} image_path={image_path}")
    print(f"pred_items={pred_items}")
    if normalize_bbox_to_1000:
        print(f"gt_items_abs={raw_gt_items}")
    print(f"gt_items={gt_items}")
    format_r = grounding_reward.string_match.format_reward(predict_str)
    acc = grounding_reward.compute_score_accuracy(
        predict_str=predict_str,
        ground_truth=ground_truth,
        image_path=image_path,
        image_size=image_size,
        assume_qwen_normalized=normalize_bbox_to_1000,
    )
    if normalize_bbox_to_1000:
        acc_no_norm = grounding_reward.compute_score_accuracy(
            predict_str=predict_str,
            ground_truth=ground_truth,
            image_path=image_path,
            image_size=image_size,
            assume_qwen_normalized=False,
        )
    score = grounding_reward.compute_score(
        predict_str=predict_str,
        ground_truth=ground_truth,
        image_path=image_path,
        format_score=format_score,
        image_size=image_size,
        assume_qwen_normalized=normalize_bbox_to_1000,
    )
    print(f"format_reward={format_r:.4f}")
    print(f"accuracy={acc:.4f}")
    if normalize_bbox_to_1000:
        print(f"accuracy_no_norm={acc_no_norm:.4f}")
    print(f"score={score:.4f} (format_score={format_score})")


def _run_clicking(
    predict_str: str,
    ground_truth: str,
    image_path: Optional[str],
    image_size: Optional[Tuple[int, int]],
    normalize_bbox_to_1000: bool,
    format_score: float,
) -> None:
    _print_section("Clicking")
    if image_size is None and image_path is None:
        print("image_size or image_path is required for clicking checks")
        return
    if image_size is None:
        img_width, img_height = grounding_reward.get_image_dimensions(image_path)
    else:
        img_width, img_height = image_size
    pred_point = click_reward._parse_point_prediction(
        predict_str,
        img_width,
        img_height,
        assume_qwen_normalized=normalize_bbox_to_1000,
    )
    raw_gt_bboxes = [
        item["bbox"]
        for item in grounding_reward.parse_ground_truth_items(
            ground_truth,
            img_width=img_width,
            img_height=img_height,
            assume_qwen_normalized=False,
        )
    ]
    gt_bboxes = [
        item["bbox"]
        for item in grounding_reward.parse_ground_truth_items(
            ground_truth,
            img_width=img_width,
            img_height=img_height,
            assume_qwen_normalized=normalize_bbox_to_1000,
        )
    ]
    print(f"normalize_bbox_to_1000={normalize_bbox_to_1000}")
    print(f"image_size={(img_width, img_height)} image_path={image_path}")
    print(f"pred_point={pred_point}")
    if normalize_bbox_to_1000:
        print(f"gt_bboxes_abs={raw_gt_bboxes}")
    print(f"gt_bboxes={gt_bboxes}")
    format_r = grounding_reward.string_match.format_reward(predict_str)
    acc = click_reward.compute_score_accuracy(
        predict_str=predict_str,
        ground_truth=ground_truth,
        image_path=image_path,
        image_size=image_size,
        assume_qwen_normalized=normalize_bbox_to_1000,
    )
    if normalize_bbox_to_1000:
        acc_no_norm = click_reward.compute_score_accuracy(
            predict_str=predict_str,
            ground_truth=ground_truth,
            image_path=image_path,
            image_size=image_size,
            assume_qwen_normalized=False,
        )
    score = click_reward.compute_score(
        predict_str=predict_str,
        ground_truth=ground_truth,
        image_path=image_path,
        format_score=format_score,
        image_size=image_size,
        assume_qwen_normalized=normalize_bbox_to_1000,
    )
    print(f"format_reward={format_r:.4f}")
    print(f"accuracy={acc:.4f}")
    if normalize_bbox_to_1000:
        print(f"accuracy_no_norm={acc_no_norm:.4f}")
    print(f"score={score:.4f} (format_score={format_score})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual reward sanity checks")
    parser.add_argument("--list-cases", action="store_true", help="List built-in cases and exit")
    parser.add_argument("--run-all", action="store_true", help="Run all built-in cases")
    parser.add_argument("--case", action="append", default=argparse.SUPPRESS, help="Run a specific case (repeatable)")
    parser.add_argument("--mode", choices=("grounding", "clicking", "both"), default=argparse.SUPPRESS)
    parser.add_argument("--predict-grounding", default=argparse.SUPPRESS)
    parser.add_argument("--gt-grounding", default=argparse.SUPPRESS)
    parser.add_argument("--predict-click", default=argparse.SUPPRESS)
    parser.add_argument("--gt-click", default=argparse.SUPPRESS)
    parser.add_argument("--image-size", default=argparse.SUPPRESS, help="Example: 640,480 or 640x480")
    parser.add_argument("--image-path", default=argparse.SUPPRESS)
    parser.add_argument(
        "--normalize-bbox-to-1000",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Assume predictions are in 0-1000 and convert GT to 0-1000",
    )
    parser.add_argument("--format-score", type=float, default=argparse.SUPPRESS)
    args = parser.parse_args()
    args_dict = vars(args)

    if args_dict.get("list_cases"):
        _list_cases()
        return

    def _build_run_values(base: dict, case: Optional[dict] = None) -> dict:
        values = dict(base)
        if case:
            values.update(case)
        if "image_size" in args_dict:
            values["image_size"] = _parse_image_size(args_dict["image_size"])
        for key in (
            "mode",
            "predict_grounding",
            "gt_grounding",
            "predict_click",
            "gt_click",
            "image_path",
            "normalize_bbox_to_1000",
            "format_score",
        ):
            if key in args_dict:
                values[key] = args_dict[key]
        return values

    run_cases: list[dict] = []
    if args_dict.get("run_all") or args_dict.get("case"):
        if args_dict.get("run_all"):
            run_cases = CASES[:]
        if args_dict.get("case"):
            run_cases = _select_cases(args_dict["case"])
    else:
        run_cases = [{"name": "custom", **CONFIG}]

    for case in run_cases:
        values = _build_run_values(CONFIG, case)
        name = values.get("name", "custom")
        _print_case_header(name)
        image_size = values.get("image_size")
        image_path = values.get("image_path") or None
        normalize = bool(values.get("normalize_bbox_to_1000", False))
        format_score = float(values.get("format_score", CONFIG["format_score"]))
        mode = values.get("mode", CONFIG["mode"])

        if mode in ("grounding", "both"):
            _run_grounding(
                predict_str=values["predict_grounding"],
                ground_truth=values["gt_grounding"],
                image_path=image_path,
                image_size=image_size,
                normalize_bbox_to_1000=normalize,
                format_score=format_score,
            )

        if mode in ("clicking", "both"):
            _run_clicking(
                predict_str=values["predict_click"],
                ground_truth=values["gt_click"],
                image_path=image_path,
                image_size=image_size,
                normalize_bbox_to_1000=normalize,
                format_score=format_score,
            )
        print("END CASE")


if __name__ == "__main__":
    main()
