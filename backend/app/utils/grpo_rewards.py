"""Shared deterministic GRPO reward & prompt utilities (re-exported from training.src)."""

from training.src.prompts import (
    SYSTEM_PROMPT,
    XML_COT_FORMAT,
    extract_first_numeric_token,
    extract_hash_answer,
    extract_think_trace,
    extract_xml_answer,
    normalize_numeric_string,
    parse_numeric_decimal,
)
from training.src.rewards import (
    DEFAULT_REWARD_WEIGHTS,
    MAX_TOTAL_REWARD,
    MIN_TOTAL_REWARD,
    REWARD_SPECS,
    combined_reward_func,
    correctness_reward_func,
    evaluate_completion_rewards,
    format_reward_func,
    numeric_answer_reward_func,
    reasoning_structure_reward_func,
)

__all__ = [
    "SYSTEM_PROMPT",
    "XML_COT_FORMAT",
    "DEFAULT_REWARD_WEIGHTS",
    "MAX_TOTAL_REWARD",
    "MIN_TOTAL_REWARD",
    "REWARD_SPECS",
    "extract_first_numeric_token",
    "extract_hash_answer",
    "extract_think_trace",
    "extract_xml_answer",
    "normalize_numeric_string",
    "parse_numeric_decimal",
    "combined_reward_func",
    "correctness_reward_func",
    "evaluate_completion_rewards",
    "format_reward_func",
    "numeric_answer_reward_func",
    "reasoning_structure_reward_func",
]
