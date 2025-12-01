#!/usr/bin/env python3
"""Unified reward function for counting, grounding, clicking, and search tasks.

This reward function handles multiple vision-language tasks:
- Counting/Search: String matching (tallyqa, oodvqa, pixmo, visionprobe, pixelreasoner)
- Grounding: Perception-R1–style IoU/F1 with penalties (refcocog, aerialvg, objects365_grounding)
- Clicking: Point-in-bbox evaluation (groundui, mobile/desktop/web UIs)

Reward = format_score × format + (1 − format_score) × accuracy (format_score defaults to 0.2).
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
from PIL import Image

__all__ = [
    "format_reward",
    "acc_reward",
    "compute_score",
    "compute_score_from_data_source",
]

GROUNDING_COMPONENT_WEIGHTS = {
    # Matches Perception-R1 defaults: IOU weight=1.0, F1 scale=0.75, penalty=0.5.
    "location": 1.0,
    "recall": 0.75,
    "penalty": 0.5,
}
GROUNDING_IOU_THRESHOLD = 0.5

# Default assumes Qwen2.5 outputs absolute pixels; enable env var for legacy Qwen3 normalized coords.
ASSUME_QWEN_NORMALIZED_BBOX = os.getenv("CGS_QWEN_BBOX_NORMALIZED", "0").lower() not in {"0", "false", "no"}

# ============================================================================
# Format Checking (from string_match.py)
# ============================================================================

_FORMAT_PATTERN = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>\s*\Z", re.DOTALL)
_ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_CHOICE_PREFIX_PATTERN = re.compile(r"^[A-Za-z][\.\)]\s*")


def _extract_answer(predict_str: str) -> str:
    """Extract answer from <answer></answer> tags."""
    answer_match = _ANSWER_PATTERN.search(predict_str)
    candidate = answer_match.group(1).strip() if answer_match else predict_str.strip()
    candidate = _CHOICE_PREFIX_PATTERN.sub("", candidate)
    return candidate


def format_reward(predict_str: str) -> float:
    """Check if prediction follows <think></think><answer></answer> format."""
    if not predict_str:
        return 0.0

    if not re.fullmatch(_FORMAT_PATTERN, predict_str):
        return 0.0

    answer_text = _extract_answer(predict_str).strip()
    return 1.0 if answer_text else 0.0


# ============================================================================
# String Matching (for Counting/Search tasks)
# ============================================================================

def _strip_string(text: str | None) -> str:
    """Normalize text for string matching."""
    if text is None:
        return ""

    # Standardize whitespace and symbols
    text = text.replace("\n", " ").replace("\t", " ")
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")

    # Remove currency, percentage, formatting markers
    for token in ("$", "£", "€", "¥", "%", "‰", ",", "\\", "°"):
        text = text.replace(token, "")

    text = text.strip()
    if text.lower().startswith("answer:"):
        text = text[7:].strip()
    if text.lower().startswith("final answer:"):
        text = text[13:].strip()

    # Drop outer quotes and trailing punctuation
    text = text.strip("'\"")
    if text.endswith("."):
        text = text[:-1]
    text = text.strip()

    # Collapse whitespace and lowercase
    text = re.sub(r"\s+", " ", text)
    text = text.lower()

    return text


def string_match_reward(predict_str: str, ground_truth: str) -> float:
    """Compute accuracy reward via string matching."""
    predicted = _strip_string(_extract_answer(predict_str))
    truth = _strip_string(ground_truth)

    if not predicted and not truth:
        return 0.0

    # Try exact match first
    if predicted == truth:
        return 1.0

    # Fallback: numeric comparison
    number_pattern = re.compile(r"[-+]?\d+(?:\.\d+)?")
    pred_numbers = number_pattern.findall(predicted)
    truth_numbers = number_pattern.findall(truth)
    if pred_numbers and truth_numbers and pred_numbers == truth_numbers:
        return 1.0

    return 0.0


# ============================================================================
# Geometric Evaluation (for Grounding/Clicking tasks)
# ============================================================================

def parse_json_from_text(text: str) -> Optional[List]:
    """Extract JSON array from text, handling markdown code blocks."""
    # Try to find JSON in code blocks
    code_block_pattern = r'```(?:json)?\s*(\[.*?\])\s*```'
    matches = re.findall(code_block_pattern, text, re.DOTALL)

    if matches:
        try:
            return json.loads(matches[0])
        except json.JSONDecodeError:
            pass

    # Try to find raw JSON array
    json_pattern = r'\[\s*\{.*?\}\s*\]'
    matches = re.findall(json_pattern, text, re.DOTALL)

    if matches:
        try:
            return json.loads(matches[0])
        except json.JSONDecodeError:
            pass

    return None


def _normalize_label(label: Optional[str]) -> str:
    if label is None:
        return ""
    return str(label).strip().lower()


def convert_qwen_point_to_standard(point_qwen: List[float], img_width: int, img_height: int) -> np.ndarray:
    """Convert Qwen2.5-VL point format (0-1000 normalized) to absolute pixels.

    Args:
        point_qwen: [x, y] in 0-1000 range
        img_width: Image width in pixels
        img_height: Image height in pixels

    Returns:
        [x, y] in absolute pixels
    """
    x_norm, y_norm = point_qwen

    # Convert from 0-1000 normalized to absolute pixels
    x_abs = (x_norm / 1000.0) * img_width
    y_abs = (y_norm / 1000.0) * img_height

    return np.array([x_abs, y_abs])


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """Get image dimensions from file.

    Args:
        image_path: Path to image file

    Returns:
        (width, height) tuple
    """
    try:
        with Image.open(image_path) as img:
            return img.width, img.height
    except Exception as e:
        raise ValueError(f"Failed to load image {image_path}: {e}")


def _convert_bbox_coords(
    bbox_coords: List[float],
    img_width: Optional[int],
    img_height: Optional[int],
) -> Optional[np.ndarray]:
    if not isinstance(bbox_coords, list) or len(bbox_coords) != 4:
        return None

    try:
        coords = [float(x) for x in bbox_coords]
    except (TypeError, ValueError):
        return None

    if img_width and img_height:
        max_coord = max(coords)
        min_coord = min(coords)
        if 0.0 <= max_coord <= 1.0:
            x_min, y_min, x_max, y_max = coords
            coords = [
                x_min * img_width,
                y_min * img_height,
                x_max * img_width,
                y_max * img_height,
            ]
        elif (
            ASSUME_QWEN_NORMALIZED_BBOX
            and 0.0 <= min_coord
            and max_coord <= 1000.0
        ):
            # Qwen (2.5/3.0) style normalized coords in 0-1000 range.
            x_min, y_min, x_max, y_max = coords
            coords = [
                (x_min / 1000.0) * img_width,
                (y_min / 1000.0) * img_height,
                (x_max / 1000.0) * img_width,
                (y_max / 1000.0) * img_height,
            ]

    x1, y1, x2, y2 = coords
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return np.array([x1, y1, x2, y2], dtype=float)


def parse_prediction_items(text: str, image_path: Optional[str]) -> List[Dict[str, Any]]:
    """Parse predicted bbox items (bbox + optional label)."""
    parsed = parse_json_from_text(text)
    if not parsed:
        return []

    img_width = img_height = None
    if image_path:
        try:
            img_width, img_height = get_image_dimensions(image_path)
        except Exception:
            img_width = img_height = None

    items = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        bbox = _convert_bbox_coords(item.get("bbox_2d"), img_width, img_height)
        if bbox is None:
            continue
        label = _normalize_label(item.get("label", ""))
        items.append({"bbox": bbox, "label": label})
    return items


def parse_ground_truth_items(gt_answer: str) -> List[Dict[str, Any]]:
    """Parse ground truth annotations (bbox + label)."""
    parsed = parse_json_from_text(gt_answer)
    if not parsed:
        return []

    items = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        bbox = _convert_bbox_coords(item.get("bbox_2d"), None, None)
        if bbox is None:
            continue
        label = _normalize_label(item.get("label", ""))
        items.append({"bbox": bbox, "label": label})
    return items


def parse_ground_truth_bboxes(gt_answer: str) -> List[np.ndarray]:
    """Parse ground truth bounding boxes (already in absolute pixel format)."""
    return [item["bbox"] for item in parse_ground_truth_items(gt_answer)]


def parse_point_prediction(text: str, img_width: int, img_height: int) -> Optional[np.ndarray]:
    """Parse point prediction from model output (Qwen format).

    Args:
        text: Model output text
        img_width: Image width for conversion
        img_height: Image height for conversion

    Returns:
        Point array in [x, y] format (absolute pixels), or None if parse failed
    """
    parsed = parse_json_from_text(text)

    if not parsed or len(parsed) == 0:
        return None

    # Take the first point
    item = parsed[0]
    if not isinstance(item, dict):
        return None

    point_coords = item.get('point_2d')
    if not point_coords:
        return None

    if not isinstance(point_coords, list) or len(point_coords) != 2:
        return None

    try:
        # Convert from Qwen format (0-1000 normalized)
        point = convert_qwen_point_to_standard(point_coords, img_width, img_height)
        return point
    except (ValueError, TypeError):
        return None


def point_in_bbox(point: np.ndarray, bbox: np.ndarray) -> bool:
    """Check if a point is inside a bounding box.

    Args:
        point: Point coordinates [x, y]
        bbox: Bounding box [x1, y1, x2, y2]

    Returns:
        True if point is inside bbox, False otherwise
    """
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


# ============================================================================
# Hungarian Matching (for Multi-bbox Grounding)
# ============================================================================

def iou_matrix(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """Compute IoU matrix between prediction and GT boxes.

    Args:
        pred_boxes: (N, 4) array [x1, y1, x2, y2]
        gt_boxes: (M, 4) array [x1, y1, x2, y2]

    Returns:
        (N, M) IoU matrix
    """
    pred_boxes = np.asarray(pred_boxes, dtype=float)
    gt_boxes = np.asarray(gt_boxes, dtype=float)
    N, M = pred_boxes.shape[0], gt_boxes.shape[0]

    if N == 0 or M == 0:
        return np.zeros((N, M), dtype=float)

    # Areas
    pa = (pred_boxes[:, 2] - pred_boxes[:, 0]).clip(min=0) * \
         (pred_boxes[:, 3] - pred_boxes[:, 1]).clip(min=0)
    ga = (gt_boxes[:, 2] - gt_boxes[:, 0]).clip(min=0) * \
         (gt_boxes[:, 3] - gt_boxes[:, 1]).clip(min=0)

    # Intersections
    ix1 = np.maximum(pred_boxes[:, None, 0], gt_boxes[None, :, 0])
    iy1 = np.maximum(pred_boxes[:, None, 1], gt_boxes[None, :, 1])
    ix2 = np.minimum(pred_boxes[:, None, 2], gt_boxes[None, :, 2])
    iy2 = np.minimum(pred_boxes[:, None, 3], gt_boxes[None, :, 3])
    iw = (ix2 - ix1).clip(min=0)
    ih = (iy2 - iy1).clip(min=0)
    inter = iw * ih

    # Union
    union = pa[:, None] + ga[None, :] - inter
    union = np.maximum(union, 1e-12)  # avoid /0

    return inter / union


def evaluate_detections_hungarian(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thr: float = 0.5,
    return_matches: bool = False,
) -> Dict[str, Any]:
    """Evaluate detections using Hungarian matching.

    Args:
        pred_boxes: (N, 4) prediction boxes
        gt_boxes: (M, 4) GT boxes
        iou_thr: IoU threshold for matching

    Returns:
        Dictionary with tp, fp, fn, mean_iou_tp, precision, recall, f1
    """
    ious = iou_matrix(pred_boxes, gt_boxes)
    N, M = ious.shape

    matches: List[Tuple[int, int, float]] = []

    if N == 0 or M == 0:
        tp = 0
        fp = N
        fn = M
        precision = 0.0 if N > 0 else (1.0 if M == 0 else 0.0)
        recall = 0.0 if M > 0 else (1.0 if N == 0 else 0.0)
        f1 = 0.0
        mean_iou_tp = None

        result = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "mean_iou_tp": mean_iou_tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        if return_matches:
            result["matches"] = matches
        return result

    # Hungarian matching
    try:
        from scipy.optimize import linear_sum_assignment

        # Cost = 1 - IoU; disallow pairs below threshold
        cost = 1.0 - ious
        cost[ious < iou_thr] = 1e6
        row_ind, col_ind = linear_sum_assignment(cost)

        matches = []
        used_pred = set()
        used_gt = set()

        for r, c in zip(row_ind, col_ind):
            if ious[r, c] >= iou_thr and r not in used_pred and c not in used_gt:
                matches.append((r, c, float(ious[r, c])))
                used_pred.add(r)
                used_gt.add(c)

        tp = len(matches)
        fp = N - tp
        fn = M - tp

    except ImportError:
        # Fallback to greedy if scipy not available
        order = np.argsort(ious.max(axis=1))[::-1]
        used_gt = set()
        matches = []

        for pi in order:
            gt_idx = np.argmax(ious[pi])
            iou = ious[pi, gt_idx]
            if iou >= iou_thr and gt_idx not in used_gt:
                matches.append((pi, int(gt_idx), float(iou)))
                used_gt.add(int(gt_idx))

        tp = len(matches)
        fp = N - tp
        fn = M - tp

    # Compute metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    mean_iou_tp = float(np.mean([m[2] for m in matches])) if tp > 0 else None

    result = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "mean_iou_tp": mean_iou_tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    if return_matches:
        result["matches"] = matches
    return result


def grounding_component_score(
    pred_items: List[Dict[str, Any]],
    gt_items: List[Dict[str, Any]],
    weights: Dict[str, float],
    iou_threshold: float,
) -> float:
    if not gt_items:
        return 0.0

    pred_boxes = np.array([item["bbox"] for item in pred_items], dtype=float) if pred_items else np.zeros((0, 4))
    gt_boxes = np.array([item["bbox"] for item in gt_items], dtype=float)

    results = evaluate_detections_hungarian(
        pred_boxes,
        gt_boxes,
        iou_thr=iou_threshold,
        return_matches=True,
    )
    mean_iou = results["mean_iou_tp"] or 0.0
    f1 = results["f1"]
    num_pred = len(pred_items)
    num_gt = len(gt_items)
    tp = results["tp"]
    fp_rate = (num_pred - tp) / num_pred if num_pred > 0 else 0.0
    fn_rate = (num_gt - tp) / num_gt if num_gt > 0 else 0.0
    miss_penalty = 0.5 * (fp_rate + fn_rate)

    score = (
        weights["location"] * mean_iou
        + weights["recall"] * f1
        - weights["penalty"] * miss_penalty
    )
    return float(np.clip(score, 0.0, 1.0))


def grounding_reward(
    predict_str: str,
    ground_truth: str,
    image_path: Optional[str],
    format_reward_value: float,
    format_score: float,
    component_weights: Dict[str, float],
    iou_threshold: float,
) -> float:
    if image_path is None:
        return format_score * format_reward_value

    pred_items = parse_prediction_items(predict_str, image_path)
    gt_items = parse_ground_truth_items(ground_truth)

    component_score = grounding_component_score(
        pred_items,
        gt_items,
        component_weights,
        iou_threshold,
    )
    total = format_score * format_reward_value + (1.0 - format_score) * component_score
    return float(np.clip(total, 0.0, 1.0))


def clicking_reward(pred_text: str, gt_answer: str, image_path: str) -> float:
    """Compute reward for clicking tasks (point in bbox).

    Args:
        pred_text: Model output (predicted point)
        gt_answer: Ground truth bbox JSON
        image_path: Path to image

    Returns:
        1.0 if point is inside bbox, 0.0 otherwise
    """
    try:
        img_width, img_height = get_image_dimensions(image_path)
    except Exception:
        return 0.0

    # Parse predicted point
    pred_point = parse_point_prediction(pred_text, img_width, img_height)
    if pred_point is None:
        return 0.0

    # Parse ground truth bbox
    gt_bboxes = parse_ground_truth_bboxes(gt_answer)
    if not gt_bboxes:
        return 0.0

    # Check if point is inside bbox (take first bbox for clicking tasks)
    gt_bbox = gt_bboxes[0]
    inside = point_in_bbox(pred_point, gt_bbox)

    return 1.0 if inside else 0.0


# ============================================================================
# Task Detection and Routing
# ============================================================================

TASK_TYPE_MAP = {
    # Counting tasks
    'tallyqa': 'counting',
    'oodvqa': 'counting',
    'objects365_counting': 'counting',
    'multihop': 'counting',
    'pixmo': 'counting',

    # Grounding tasks
    'refcocog': 'grounding',
    'aerialvg': 'grounding',
    'objects365_grounding': 'grounding',

    # UI Clicking tasks
    'groundui': 'clicking',
    'osatlas': 'clicking',

    # Search tasks
    'visionprobe': 'search',
    'pixelreasoner': 'search',
}


def get_task_type(data_source: str) -> str:
    """Get task type from data_source.

    Args:
        data_source: Data source name (e.g., "tallyqa", "refcocog")

    Returns:
        Task type: "counting", "grounding", "clicking", or "search"
    """
    return TASK_TYPE_MAP.get(data_source, 'counting')  # Default to counting


# ============================================================================
# Main Reward Function
# ============================================================================

def compute_score(
    predict_str: str,
    ground_truth: str,
    data_source: str,
    image_path: Optional[str] = None,
    format_score: float = 0.5,
    task_type: Optional[str] = None,
) -> float:
    """Compute combined reward (format + accuracy).

    Args:
        predict_str: Model prediction
        ground_truth: Ground truth answer
        data_source: Task data source
        image_path: Path to image (for geometric tasks)
        format_score: Weight for format reward (default 0.5)

    Returns:
        Combined reward value
    """
    # 1. Format reward
    format_r = format_reward(predict_str)

    # 2. Accuracy reward (route by task type)
    if not task_type:
        task_type = get_task_type(data_source)

    if task_type == 'grounding':
        return grounding_reward(
            predict_str=predict_str,
            ground_truth=ground_truth,
            image_path=image_path,
            format_reward_value=format_r,
            format_score=format_score,
            component_weights=GROUNDING_COMPONENT_WEIGHTS,
            iou_threshold=GROUNDING_IOU_THRESHOLD,
        )

    if task_type in ['counting', 'search']:
        # String matching
        acc_r = string_match_reward(predict_str, ground_truth)

    elif task_type == 'clicking':
        # Point in bbox (requires image)
        if image_path is None:
            acc_r = 0.0
        else:
            acc_r = clicking_reward(predict_str, ground_truth, image_path)

    else:
        # Unknown task type, fallback to string matching
        acc_r = string_match_reward(predict_str, ground_truth)

    # 3. Combine format + accuracy
    total_reward = (1.0 - format_score) * acc_r + format_score * format_r

    return total_reward


def compute_score_from_data_source(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict] = None,
    format_score: float = 0.5,
    **kwargs
) -> float:
    """Adapter for VeRL custom_reward_function interface.

    This is the main entry point called by VeRL's reward manager.

    Args:
        data_source: Task data source (e.g., "tallyqa", "refcocog")
        solution_str: Model's generated response
        ground_truth: Ground truth answer from dataset
        extra_info: Extra information dict (contains image paths)
        format_score: Weight for format reward (default 0.5)
        **kwargs: Additional keyword arguments

    Returns:
        Reward value (0.0 to 1.0)
    """
    # Extract image path and task type from extra_info
    image_path = None
    task_type = None
    if extra_info is not None:
        task_type = extra_info.get('task_type')
        images = extra_info.get('images', [])
        if images and len(images) > 0:
            image_path = images[0]

    return compute_score(
        predict_str=solution_str,
        ground_truth=ground_truth,
        data_source=data_source,
        image_path=image_path,
        format_score=format_score,
        task_type=task_type,
    )
