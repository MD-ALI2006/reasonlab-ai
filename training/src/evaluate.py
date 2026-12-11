"""Reproducible Phase 3 evaluation and honest comparison framework.

Produces the 4 Phase 3 evaluation files:
- base_model_results.json
- grpo_model_results.json
- comparison_report.json
- sample_comparisons.json
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from training.src.prompts import extract_think_trace
from training.src.rewards import evaluate_completion_rewards


class MissingModelError(FileNotFoundError):
    """Raised when a required trained model or LoRA adapter directory is missing."""


def verify_lora_adapter_exists(lora_dir: str | Path) -> Path:
    """Verify that a saved LoRA adapter directory exists and contains model artifacts."""
    path = Path(lora_dir)
    if not path.is_dir():
        raise MissingModelError(
            f"Trained LoRA adapter directory not found: '{path}'. Run GRPO training before evaluating."
        )
    files = [p for p in path.iterdir() if p.is_file()]
    if not files:
        raise MissingModelError(
            f"Trained LoRA adapter directory '{path}' is empty. Ensure model.save_lora() completed."
        )
    return path


def _default_vllm_batch_generator(
    model: Any,
    tokenizer: Any,
    lora_request: Any,
    max_tokens: int,
) -> Callable[[list[Any]], list[tuple[str, float]]]:
    """Build a per-prompt deterministic greedy generator using Unsloth fast_generate."""
    from vllm import SamplingParams

    sampling_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)

    def _generate(eval_rows: list[dict[str, Any]]) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = []
        for row in eval_rows:
            prompt_text = tokenizer.apply_chat_template(
                row["prompt"], tokenize=False, add_generation_prompt=True
            )
            t0 = time.perf_counter()
            try:
                outs = model.fast_generate(
                    [prompt_text],
                    sampling_params=sampling_params,
                    lora_request=lora_request,
                    use_tqdm=False,  # keep batch-run logs readable
                )
            except TypeError:
                outs = model.fast_generate(
                    [prompt_text],
                    sampling_params=sampling_params,
                    lora_request=lora_request,
                )
            elapsed = time.perf_counter() - t0
            text = outs[0].outputs[0].text if outs and outs[0].outputs else ""
            results.append((text, elapsed))
        return results

    return _generate


def run_model_evaluation(
    eval_ds: Any,
    *,
    model_label: str,
    model_role: str,
    model: Any = None,
    tokenizer: Any = None,
    lora_request: Any = None,
    adapter_path: str | None = None,
    generator_fn: Callable[[list[dict[str, Any]]], list[tuple[str, float]]] | None = None,
    dataset_name: str = "openai/gsm8k",
    eval_split: str = "test",
    seed: int = 3407,
    max_tokens: int = 512,
    reward_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate a base or GRPO model reproducibly and compute full metrics."""
    rows = [dict(r) for r in eval_ds]
    if not rows:
        raise ValueError("Evaluation dataset is empty.")

    if generator_fn is None:
        if model is None or tokenizer is None:
            raise MissingModelError(
                f"Cannot evaluate '{model_label}': model/tokenizer not loaded and no generator_fn supplied."
            )
        generator_fn = _default_vllm_batch_generator(model, tokenizer, lora_request, max_tokens)

    generated = generator_fn(rows)
    if len(generated) != len(rows):
        raise RuntimeError(
            f"Generator returned {len(generated)} outputs for {len(rows)} evaluation prompts."
        )

    records: list[dict[str, Any]] = []
    correct_count = 0
    incorrect_count = 0
    error_count = 0
    strict_count = 0
    soft_count = 0
    numeric_count = 0
    resp_chars_sum = 0
    reasoning_chars_sum = 0
    total_time_s = 0.0

    corr_r_sum = 0.0
    fmt_r_sum = 0.0
    reas_r_sum = 0.0
    num_r_sum = 0.0
    total_r_sum = 0.0

    for idx, (row, (resp_text, inf_time_s)) in enumerate(zip(rows, generated)):
        try:
            text = "" if resp_text is None else str(resp_text)
            elapsed = max(0.0, float(inf_time_s))
            scored = evaluate_completion_rewards(text, str(row["answer"]), weights=reward_weights)
            scores = scored["scores"]

            if scored["is_correct"]:
                correct_count += 1
            else:
                incorrect_count += 1
            if scored["is_strict_format"]:
                strict_count += 1
            if scored["is_soft_format"]:
                soft_count += 1
            if scored["is_numeric"]:
                numeric_count += 1

            resp_chars_sum += len(text)
            reasoning_chars_sum += len(extract_think_trace(text))
            total_time_s += elapsed

            corr_r_sum += scores["correctness_reward_func"]
            fmt_r_sum += scores["format_reward_func"]
            reas_r_sum += scores["reasoning_structure_reward_func"]
            num_r_sum += scores["numeric_answer_reward_func"]
            total_r_sum += scored["total_reward"]

            records.append(
                {
                    "sample_id": idx,
                    "question": row["question_text"],
                    "ground_truth": str(row["answer"]),
                    "response": text,
                    "extracted_answer": scored["extracted_answer"],
                    "normalized_extracted_answer": scored["normalized_extracted_answer"],
                    "is_correct": scored["is_correct"],
                    "is_strict_format": scored["is_strict_format"],
                    "is_soft_format": scored["is_soft_format"],
                    "response_length_chars": len(text),
                    "inference_time_seconds": round(elapsed, 4),
                    "rewards": {**scores, "total_reward": scored["total_reward"]},
                    "eval_error": None,
                }
            )
        except Exception as exc:
            error_count += 1
            incorrect_count += 1
            records.append(
                {
                    "sample_id": idx,
                    "question": str(row.get("question_text", "")),
                    "ground_truth": str(row.get("answer", "")),
                    "response": "",
                    "extracted_answer": "",
                    "normalized_extracted_answer": "",
                    "is_correct": False,
                    "is_strict_format": False,
                    "is_soft_format": False,
                    "response_length_chars": 0,
                    "inference_time_seconds": 0.0,
                    "rewards": {
                        "correctness_reward_func": -1.0,
                        "format_reward_func": -0.5,
                        "reasoning_structure_reward_func": -0.5,
                        "numeric_answer_reward_func": -0.5,
                        "total_reward": -2.5,
                    },
                    "eval_error": str(exc),
                }
            )

    n = len(rows)
    return {
        "data_source": "real_colab_evaluation",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_label": model_label,
        "model_role": model_role,
        "adapter_path": adapter_path,
        "dataset_name": dataset_name,
        "eval_split": eval_split,
        "seed": seed,
        "decoding": {"temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens},
        "total_questions": n,
        "correct_answers": correct_count,
        "incorrect_answers": incorrect_count,
        "evaluation_errors": error_count,
        "accuracy": round(correct_count / n, 4),
        "strict_format_compliance": round(strict_count / n, 4),
        "soft_format_compliance": round(soft_count / n, 4),
        "numeric_answer_rate": round(numeric_count / n, 4),
        "avg_response_length_chars": round(resp_chars_sum / n, 2),
        "avg_reasoning_chars": round(reasoning_chars_sum / n, 2),
        "avg_inference_time_seconds": round(total_time_s / n, 4),
        "total_inference_time_seconds": round(total_time_s, 4),
        "avg_correctness_reward": round(corr_r_sum / n, 4),
        "avg_format_reward": round(fmt_r_sum / n, 4),
        "avg_reasoning_structure_reward": round(reas_r_sum / n, 4),
        "avg_numeric_answer_reward": round(num_r_sum / n, 4),
        "avg_total_reward": round(total_r_sum / n, 4),
        "records": records,
    }


def build_comparison_report(base_results: dict[str, Any], grpo_results: dict[str, Any]) -> dict[str, Any]:
    """Compute an honest comparison report strictly from base_model_results & grpo_model_results."""
    if base_results["total_questions"] != grpo_results["total_questions"]:
        raise ValueError(
            "Base and GRPO evaluations must cover the exact same number of held-out questions."
        )

    base_acc = float(base_results["accuracy"])
    grpo_acc = float(grpo_results["accuracy"])
    acc_pp = round((grpo_acc - base_acc) * 100.0, 2)

    base_corr_r = float(base_results["avg_correctness_reward"])
    grpo_corr_r = float(grpo_results["avg_correctness_reward"])
    corr_r_delta = round(grpo_corr_r - base_corr_r, 4)

    base_fmt = float(base_results["strict_format_compliance"])
    grpo_fmt = float(grpo_results["strict_format_compliance"])
    fmt_pp = round((grpo_fmt - base_fmt) * 100.0, 2)

    base_time = float(base_results["avg_inference_time_seconds"])
    grpo_time = float(grpo_results["avg_inference_time_seconds"])
    time_delta = round(grpo_time - base_time, 4)

    base_len = float(base_results["avg_response_length_chars"])
    grpo_len = float(grpo_results["avg_response_length_chars"])
    len_delta = round(grpo_len - base_len, 2)

    base_total_r = float(base_results["avg_total_reward"])
    grpo_total_r = float(grpo_results["avg_total_reward"])
    total_r_delta = round(grpo_total_r - base_total_r, 4)

    # Honest, data-driven outcome verdict (never forces improvement)
    if acc_pp > 0:
        verdict = "improved"
        explanation = (
            f"GRPO increased exact-match GSM8K accuracy by +{acc_pp:.2f} percentage points "
            f"({base_acc * 100:.1f}% -> {grpo_acc * 100:.1f}%) and changed strict format compliance "
            f"by {fmt_pp:+.2f} pp ({base_fmt * 100:.1f}% -> {grpo_fmt * 100:.1f}%)."
        )
    elif acc_pp == 0 and (fmt_pp > 0 or total_r_delta > 0):
        verdict = "format_only_no_accuracy_gain"
        explanation = (
            f"Accuracy remained unchanged at {grpo_acc * 100:.1f}% ({acc_pp:+.2f} pp). "
            f"However, strict format compliance changed by {fmt_pp:+.2f} pp and mean reward "
            f"changed by {total_r_delta:+.4f}. More GRPO steps or larger num_generations may be needed "
            "to convert structural gains into higher mathematical accuracy."
        )
    elif acc_pp == 0:
        verdict = "no_improvement"
        explanation = (
            f"No improvement observed: accuracy stayed at {grpo_acc * 100:.1f}% (0.00 pp) and "
            f"strict format compliance changed by {fmt_pp:+.2f} pp."
        )
    else:
        verdict = "regressed"
        explanation = (
            f"Accuracy decreased by {acc_pp:.2f} percentage points ({base_acc * 100:.1f}% -> "
            f"{grpo_acc * 100:.1f}%). Strict format compliance changed by {fmt_pp:+.2f} pp and "
            f"mean reward changed by {total_r_delta:+.4f}. Check KL divergence, learning rate, or "
            "whether reward hacking / over-optimization occurred."
        )

    return {
        "data_source": base_results.get("data_source", "real_colab_evaluation"),
        "evaluated_at": grpo_results.get("evaluated_at", datetime.now(timezone.utc).isoformat()),
        "dataset_name": base_results.get("dataset_name", "openai/gsm8k"),
        "eval_split": base_results.get("eval_split", "test"),
        "total_questions": base_results["total_questions"],
        "base_model": base_results["model_label"],
        "grpo_model": grpo_results["model_label"],
        "base_accuracy": base_acc,
        "grpo_accuracy": grpo_acc,
        "accuracy_improvement_pp": acc_pp,
        "base_correctness_reward": base_corr_r,
        "grpo_correctness_reward": grpo_corr_r,
        "correctness_reward_delta": corr_r_delta,
        "base_format_compliance": base_fmt,
        "grpo_format_compliance": grpo_fmt,
        "format_compliance_delta_pp": fmt_pp,
        "base_soft_format_compliance": float(base_results["soft_format_compliance"]),
        "grpo_soft_format_compliance": float(grpo_results["soft_format_compliance"]),
        "base_avg_inference_time_s": base_time,
        "grpo_avg_inference_time_s": grpo_time,
        "inference_time_delta_s": time_delta,
        "base_avg_response_length_chars": base_len,
        "grpo_avg_response_length_chars": grpo_len,
        "response_length_delta_chars": len_delta,
        "base_avg_total_reward": base_total_r,
        "grpo_avg_total_reward": grpo_total_r,
        "avg_total_reward_delta": total_r_delta,
        "outcome_verdict": verdict,
        "honest_explanation": explanation,
    }


def build_sample_comparisons(
    base_results: dict[str, Any],
    grpo_results: dict[str, Any],
    *,
    max_representative: int = 12,
) -> dict[str, Any]:
    """Pair base and GRPO per-sample outputs honestly, tagging actual outcomes."""
    base_records = base_results.get("records", [])
    grpo_records = grpo_results.get("records", [])
    paired: list[dict[str, Any]] = []

    counts = {"improved": 0, "preserved_correct": 0, "regressed": 0, "both_incorrect": 0}
    for b, g in zip(base_records, grpo_records):
        if not b["is_correct"] and g["is_correct"]:
            category = "improved"
        elif b["is_correct"] and g["is_correct"]:
            category = "preserved_correct"
        elif b["is_correct"] and not g["is_correct"]:
            category = "regressed"
        else:
            category = "both_incorrect"
        counts[category] += 1

        paired.append(
            {
                "sample_id": b["sample_id"],
                "question": b["question"],
                "ground_truth": b["ground_truth"],
                "outcome_category": category,
                "accuracy_improved": (not b["is_correct"]) and bool(g["is_correct"]),
                "format_improved": (not b["is_strict_format"]) and bool(g["is_strict_format"]),
                "base_response": b["response"],
                "base_final_answer": b["extracted_answer"],
                "base_correct": b["is_correct"],
                "base_rewards": b["rewards"],
                "base_inference_time_s": b["inference_time_seconds"],
                "grpo_response": g["response"],
                "grpo_final_answer": g["extracted_answer"],
                "grpo_correct": g["is_correct"],
                "grpo_rewards": g["rewards"],
                "grpo_inference_time_s": g["inference_time_seconds"],
            }
        )

    # Select balanced representative sample IDs across actual outcomes
    representative_ids: list[int] = []
    for cat in ("improved", "regressed", "preserved_correct", "both_incorrect"):
        cat_items = [p["sample_id"] for p in paired if p["outcome_category"] == cat]
        representative_ids.extend(cat_items[: max(1, max_representative // 4)])
    representative_ids = representative_ids[:max_representative]

    return {
        "data_source": base_results.get("data_source", "real_colab_evaluation"),
        "evaluated_at": grpo_results.get("evaluated_at", datetime.now(timezone.utc).isoformat()),
        "dataset_name": base_results.get("dataset_name", "openai/gsm8k"),
        "eval_split": base_results.get("eval_split", "test"),
        "outcome_counts": counts,
        "representative_sample_ids": representative_ids,
        "samples": paired,
    }


def save_phase3_evaluation_bundle(
    *,
    base_results: dict[str, Any],
    grpo_results: dict[str, Any],
    output_dirs: list[str | Path],
) -> dict[str, Any]:
    """Build comparison_report & sample_comparisons and write all 4 Phase 3 JSON files."""
    comparison_report = build_comparison_report(base_results, grpo_results)
    sample_comparisons = build_sample_comparisons(base_results, grpo_results)

    files_map = {
        "base_model_results.json": base_results,
        "grpo_model_results.json": grpo_results,
        "comparison_report.json": comparison_report,
        "sample_comparisons.json": sample_comparisons,
    }

    for directory in output_dirs:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname, payload in files_map.items():
            (out_dir / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "comparison_report": comparison_report,
        "sample_comparisons": sample_comparisons,
    }
