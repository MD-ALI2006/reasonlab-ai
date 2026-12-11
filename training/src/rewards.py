"""Independent deterministic GRPO reward functions (A, B, C, D, and Combined E).

All reward functions are purely deterministic Python rules, handle malformed
inputs safely, and NEVER use Python eval().
"""

from __future__ import annotations

import math
import re
from typing import Any

from training.src.prompts import (
    extract_first_numeric_token,
    extract_think_trace,
    extract_xml_answer,
    parse_numeric_decimal,
)

DEFAULT_REWARD_WEIGHTS = {
    "correctness": 1.0,
    "format": 1.0,
    "reasoning_structure": 1.0,
    "numeric_answer": 1.0,
}

REWARD_SPECS = [
    {
        "name": "correctness_reward_func",
        "label": "A. Correctness Reward",
        "min_score": -1.0,
        "max_score": 2.0,
        "weight": DEFAULT_REWARD_WEIGHTS["correctness"],
        "description": "Awards +2.0 for canonical numeric match with ground truth; -0.5 for wrong answer; -1.0 if missing.",
    },
    {
        "name": "format_reward_func",
        "label": "B. Format Reward",
        "min_score": -0.5,
        "max_score": 1.0,
        "weight": DEFAULT_REWARD_WEIGHTS["format"],
        "description": "Awards +1.0 for strict <think>...</think>\\n\\n<answer>...</answer> structure; +0.4 soft; penalizes malformed or trailing text.",
    },
    {
        "name": "reasoning_structure_reward_func",
        "label": "C. Reasoning Structure Reward",
        "min_score": -0.5,
        "max_score": 1.0,
        "weight": DEFAULT_REWARD_WEIGHTS["reasoning_structure"],
        "description": "Rewards multi-step mathematical operations and lexical diversity inside <think>; penalizes empty or repetitive filler.",
    },
    {
        "name": "numeric_answer_reward_func",
        "label": "D. Numeric Answer Reward",
        "min_score": -0.5,
        "max_score": 0.5,
        "weight": DEFAULT_REWARD_WEIGHTS["numeric_answer"],
        "description": "Awards +0.5 for cleanly parseable normalized number in <answer>; +0.15 if extracted with unit text; -0.5 if missing/non-numeric.",
    },
]

MAX_TOTAL_REWARD = sum(spec["max_score"] * spec["weight"] for spec in REWARD_SPECS)  # 4.5
MIN_TOTAL_REWARD = sum(spec["min_score"] * spec["weight"] for spec in REWARD_SPECS)  # -2.5

_STRICT_FORMAT_RE = re.compile(
    r"^<think>\n.+?\n</think>\n\n<answer>\n.+?\n</answer>\n?$",
    flags=re.DOTALL,
)
_SOFT_FORMAT_RE = re.compile(
    r"<think>.+?</think>\s*<answer>.+?</answer>",
    flags=re.DOTALL,
)
_MATH_EXPR_RE = re.compile(r"\d+(?:\.\d+)?\s*[+\-*/=×÷]\s*\d+(?:\.\d+)?")


def _extract_response_text(completion: Any) -> str:
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict):
            return str(first.get("content", "") or "")
        return str(first)
    if isinstance(completion, dict):
        return str(completion.get("content", "") or "")
    return str(completion)


def _safe_float(val: float) -> float:
    return 0.0 if (math.isnan(val) or math.isinf(val)) else round(float(val), 6)


# A. Correctness Reward
def correctness_reward_func(
    prompts: list[Any],
    completions: list[Any],
    answer: list[str],
    **kwargs: Any,
) -> list[float]:
    scores: list[float] = []
    for comp, gt in zip(completions, answer):
        text = _extract_response_text(comp)
        extracted = extract_xml_answer(text)
        if not extracted:
            scores.append(-1.0)
            continue
        pred_dec = parse_numeric_decimal(extracted)
        if pred_dec is None:
            pred_dec = extract_first_numeric_token(extracted)
        gt_dec = parse_numeric_decimal(str(gt))
        if pred_dec is not None and gt_dec is not None and pred_dec == gt_dec:
            scores.append(2.0)
        else:
            scores.append(-0.5)
    return scores


# B. Format Reward
def format_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    scores: list[float] = []
    for comp in completions:
        text = _extract_response_text(comp)
        if not text.strip():
            scores.append(-0.5)
            continue
        single_tags = (
            text.count("<think>") == 1
            and text.count("</think>") == 1
            and text.count("<answer>") == 1
            and text.count("</answer>") == 1
        )
        if not single_tags:
            scores.append(-0.5)
            continue
        if _STRICT_FORMAT_RE.match(text):
            scores.append(1.0)
            continue
        if _SOFT_FORMAT_RE.search(text):
            trailing = text.split("</answer>", 1)[1].strip()
            penalty = min(0.3, len(trailing) * 0.002)
            scores.append(_safe_float(max(-0.5, 0.4 - penalty)))
            continue
        scores.append(-0.5)
    return scores


# C. Reasoning Structure Reward (does not reward verbosity alone)
def reasoning_structure_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    scores: list[float] = []
    for comp in completions:
        text = _extract_response_text(comp)
        think = extract_think_trace(text)
        if len(think) < 10:
            scores.append(-0.5)
            continue

        score = 0.0
        math_ops = len(_MATH_EXPR_RE.findall(think))
        if math_ops >= 2:
            score += 0.30
        elif math_ops == 1:
            score += 0.15

        lines = [ln.strip() for ln in think.splitlines() if ln.strip()]
        has_step_markers = bool(
            re.search(r"\b(step|first|next|then|therefore|so|total|remaining)\b", think, re.IGNORECASE)
        )
        if len(lines) >= 2 or has_step_markers:
            score += 0.25

        words = re.findall(r"[a-zA-Z0-9]+", think.lower())
        diversity = (len(set(words)) / len(words)) if words else 0.0
        if 40 <= len(think) <= 900 and diversity >= 0.45:
            score += 0.25
        elif diversity < 0.35:
            score -= 0.25  # Penalize repetitive filler

        distinct_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", think))
        if len(distinct_nums) >= 3:
            score += 0.20

        if len(think) > 1500:
            score -= 0.25  # Penalize excessive rambling / verbosity

        scores.append(_safe_float(max(-0.5, min(1.0, score))))
    return scores


# D. Numeric Answer Reward
def numeric_answer_reward_func(completions: list[Any], **kwargs: Any) -> list[float]:
    scores: list[float] = []
    for comp in completions:
        text = _extract_response_text(comp)
        extracted = extract_xml_answer(text)
        if not extracted:
            scores.append(-0.5)
            continue
        if parse_numeric_decimal(extracted) is not None:
            scores.append(0.5)
        elif extract_first_numeric_token(extracted) is not None:
            scores.append(0.15)
        else:
            scores.append(-0.5)
    return scores


# E. Combined Reward
def combined_reward_func(
    prompts: list[Any],
    completions: list[Any],
    answer: list[str],
    weights: dict[str, float] | None = None,
    **kwargs: Any,
) -> list[float]:
    w = {**DEFAULT_REWARD_WEIGHTS, **(weights or {})}
    r_corr = correctness_reward_func(prompts, completions, answer)
    r_fmt = format_reward_func(completions)
    r_reas = reasoning_structure_reward_func(completions)
    r_num = numeric_answer_reward_func(completions)

    return [
        _safe_float(
            w["correctness"] * c
            + w["format"] * f
            + w["reasoning_structure"] * r
            + w["numeric_answer"] * n
        )
        for c, f, r, n in zip(r_corr, r_fmt, r_reas, r_num)
    ]


def build_weighted_reward_funcs(weights: dict[str, float] | None = None) -> list[Any]:
    """Return the 4 independent reward functions scaled by config weights while preserving TRL log names."""
    w = {**DEFAULT_REWARD_WEIGHTS, **(weights or {})}

    def _wrap(fn: Any, weight: float):
        if weight == 1.0:
            return fn

        def _weighted(*args: Any, **kwargs: Any) -> list[float]:
            return [_safe_float(weight * val) for val in fn(*args, **kwargs)]

        _weighted.__name__ = fn.__name__
        _weighted.__doc__ = fn.__doc__
        return _weighted

    return [
        _wrap(correctness_reward_func, float(w["correctness"])),
        _wrap(format_reward_func, float(w["format"])),
        _wrap(reasoning_structure_reward_func, float(w["reasoning_structure"])),
        _wrap(numeric_answer_reward_func, float(w["numeric_answer"])),
    ]


def evaluate_completion_rewards(
    completion_text: str,
    ground_truth_answer: str,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute a complete deterministic reward breakdown for a single completion."""
    safe_text = "" if completion_text is None else str(completion_text)
    safe_gt = "" if ground_truth_answer is None else str(ground_truth_answer)
    wrapped = [[{"role": "assistant", "content": safe_text}]]

    extracted = extract_xml_answer(safe_text)
    pred_dec = parse_numeric_decimal(extracted)
    if pred_dec is None:
        pred_dec = extract_first_numeric_token(extracted)
    gt_dec = parse_numeric_decimal(safe_gt)

    scores = {
        "correctness_reward_func": correctness_reward_func([], wrapped, [safe_gt])[0],
        "format_reward_func": format_reward_func(wrapped)[0],
        "reasoning_structure_reward_func": reasoning_structure_reward_func(wrapped)[0],
        "numeric_answer_reward_func": numeric_answer_reward_func(wrapped)[0],
    }
    total = combined_reward_func([], wrapped, [safe_gt], weights=weights)[0]

    return {
        "extracted_answer": extracted,
        "normalized_extracted_answer": str(pred_dec) if pred_dec is not None else "",
        "normalized_ground_truth": str(gt_dec) if gt_dec is not None else safe_gt.strip(),
        "is_correct": pred_dec is not None and gt_dec is not None and pred_dec == gt_dec,
        "is_strict_format": scores["format_reward_func"] >= 1.0,
        "is_soft_format": scores["format_reward_func"] > 0.0,
        "is_numeric": scores["numeric_answer_reward_func"] >= 0.5,
        "scores": scores,
        "total_reward": total,
        "min_possible_reward": MIN_TOTAL_REWARD,
        "max_possible_reward": MAX_TOTAL_REWARD,
    }
