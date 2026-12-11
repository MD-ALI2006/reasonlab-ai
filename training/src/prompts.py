"""Prompt templates and safe XML / numeric extraction helpers for GRPO reasoning.

Important: The <think> section contains explicitly generated, user-visible
explanation steps rather than private internal model thoughts.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

SYSTEM_PROMPT = """Solve the math problem carefully and respond in the exact format below.
Note: The <think> section is an explicit, user-visible mathematical explanation of the key solution steps.

<think>
Concise step-by-step mathematical solution
</think>

<answer>
Final numerical answer
</answer>"""

XML_COT_FORMAT = """\
<think>
{think}
</think>

<answer>
{answer}
</answer>
"""


def extract_tag_content(text: str, tag: str) -> str:
    """Safely extract the content between <tag> and </tag>."""
    if not isinstance(text, str):
        return ""
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"
    if open_tag not in text:
        return ""
    segment = text.split(open_tag, 1)[1]
    if close_tag in segment:
        segment = segment.split(close_tag, 1)[0]
    return segment.strip()


def extract_think_trace(text: str) -> str:
    return extract_tag_content(text, "think")


def extract_xml_answer(text: str) -> str:
    return extract_tag_content(text, "answer")


def extract_hash_answer(text: str) -> str | None:
    """Extract ground-truth numeric solution after GSM8K's '####' delimiter."""
    if not isinstance(text, str) or "####" not in text:
        return None
    return text.split("####", 1)[1].strip()


def normalize_numeric_string(text: str) -> str:
    """Normalize equivalent numeric strings without using eval()."""
    if not isinstance(text, str):
        return ""
    cleaned = text.strip()
    if not cleaned:
        return ""
    # Strip currency symbols, percent, surrounding parentheses/brackets
    cleaned = cleaned.lstrip("$€£").rstrip("%").strip()
    # Remove thousands-separator commas inside numbers (e.g., 1,200 -> 1200)
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)
    if cleaned.endswith("."):
        cleaned = cleaned[:-1].strip()
    return cleaned


def parse_numeric_decimal(text: str) -> Decimal | None:
    """Safely parse a clean numeric string to canonical Decimal without eval()."""
    normalized = normalize_numeric_string(text)
    if not normalized:
        return None
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", normalized):
        return None
    try:
        dec = Decimal(normalized).normalize()
        # Convert -0 to 0
        if dec == 0:
            return Decimal("0")
        return dec
    except (InvalidOperation, ValueError):
        return None


def extract_first_numeric_token(text: str) -> Decimal | None:
    """Fallback numeric extraction from a short answer phrase (no eval())."""
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.strip())
    matches = re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", cleaned)
    if not matches:
        return None
    try:
        dec = Decimal(matches[-1]).normalize()
        return Decimal("0") if dec == 0 else dec
    except (InvalidOperation, ValueError):
        return None
