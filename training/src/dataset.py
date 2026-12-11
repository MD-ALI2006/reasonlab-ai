"""GSM8K dataset downloading, cleaning, leakage detection, formatting, and statistics."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

from training.src.prompts import SYSTEM_PROMPT, extract_hash_answer, parse_numeric_decimal


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _normalize_question_key(question: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(question).lower()).strip()


def prepare_gsm8k_datasets(
    *,
    dataset_name: str = "openai/gsm8k",
    dataset_config: str = "main",
    train_split: str = "train",
    test_split: str = "test",
    seed: int = 3407,
    max_train_samples: int | None = None,
    n_eval_samples: int | None = 50,
    deduplicate_leakage: bool = True,
    stats_output_path: str | Path | None = None,
) -> tuple[Dataset, Dataset, dict[str, Any]]:
    """Download, clean, validate, and split GSM8K with explicit train-test leakage checks."""
    raw_train = load_dataset(dataset_name, dataset_config, split=train_split)
    raw_test = load_dataset(dataset_name, dataset_config, split=test_split)

    def _format_and_validate(ds: Dataset) -> tuple[list[dict[str, Any]], int]:
        rows: list[dict[str, Any]] = []
        dropped = 0
        for row in ds:
            q = _clean_text(row.get("question", ""))
            ans = extract_hash_answer(row.get("answer", ""))
            if not q or ans is None or parse_numeric_decimal(ans) is None:
                dropped += 1
                continue
            rows.append(
                {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": q},
                    ],
                    "question_text": q,
                    "answer": ans.strip(),
                    "raw_solution": row.get("answer", ""),
                }
            )
        return rows, dropped

    train_rows, train_dropped = _format_and_validate(raw_train)
    test_rows, test_dropped = _format_and_validate(raw_test)

    # Check train-test overlap by normalized question text
    test_keys = {_normalize_question_key(r["question_text"]) for r in test_rows}
    leakage_count = sum(1 for r in train_rows if _normalize_question_key(r["question_text"]) in test_keys)
    if deduplicate_leakage and leakage_count > 0:
        train_rows = [r for r in train_rows if _normalize_question_key(r["question_text"]) not in test_keys]

    train_ds = Dataset.from_list(train_rows).shuffle(seed=seed)
    test_ds = Dataset.from_list(test_rows)

    if max_train_samples is not None and max_train_samples < len(train_ds):
        train_ds = train_ds.select(range(max_train_samples))
    if n_eval_samples is not None and n_eval_samples < len(test_ds):
        test_ds = test_ds.select(range(n_eval_samples))

    train_q_lens = [len(r["question_text"]) for r in train_ds]
    test_q_lens = [len(r["question_text"]) for r in test_ds]
    stats = {
        "dataset_name": dataset_name,
        "dataset_config": dataset_config,
        "seed": seed,
        "raw_train_count": len(raw_train),
        "raw_test_count": len(raw_test),
        "train_dropped_invalid": train_dropped,
        "test_dropped_invalid": test_dropped,
        "leakage_overlap_detected": leakage_count,
        "leakage_removed": deduplicate_leakage and leakage_count > 0,
        "final_train_count": len(train_ds),
        "final_eval_count": len(test_ds),
        "avg_train_question_chars": round(sum(train_q_lens) / max(1, len(train_q_lens)), 2),
        "avg_test_question_chars": round(sum(test_q_lens) / max(1, len(test_q_lens)), 2),
    }

    if stats_output_path:
        out = Path(stats_output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    return train_ds, test_ds, stats
