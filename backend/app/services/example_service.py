"""Strictly labeled illustrative schema preview (?mode=example only)."""

from __future__ import annotations

from backend.app.schemas.artifacts import (
    ComparisonReportArtifact,
    EvaluationRecord,
    ModelEvaluationResults,
    RewardBreakdown,
    RunManifest,
    SampleComparisonItem,
    SampleComparisonsArtifact,
    TrainingLogsArtifact,
    TrainingLogsSummary,
    TrainingStepLog,
)
from backend.app.utils.grpo_rewards import evaluate_completion_rewards
from training.src.evaluate import build_comparison_report, build_sample_comparisons

EXAMPLE_WARNING = (
    "ILLUSTRATIVE EXAMPLE ONLY — NOT REAL TRAINING OUTPUT. "
    "Run training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb on a Google Colab T4 GPU to generate real GRPO metrics."
)


def get_example_training_logs() -> TrainingLogsArtifact:
    steps = []
    sample_points = [
        (1, 0.001, 0.41, 0.15, 0.85, 0.001, 210.0, 5.0e-6, 0.09, 6420.0, 6950.0, 4.2, -0.25, 0.10, 0.20, 0.10),
        (25, 0.004, 0.29, 0.92, 0.94, 0.008, 224.0, 4.95e-6, 0.08, 6510.0, 7120.0, 118.0, 0.35, 0.30, 0.35, 0.22),
        (50, 0.007, 0.21, 1.75, 0.88, 0.014, 241.0, 4.78e-6, 0.07, 6540.0, 7180.0, 236.0, 0.72, 0.52, 0.51, 0.30),
        (100, 0.014, 0.13, 2.68, 0.74, 0.022, 265.0, 4.10e-6, 0.06, 6580.0, 7240.0, 472.0, 1.25, 0.74, 0.69, 0.38),
        (150, 0.021, 0.09, 3.18, 0.61, 0.029, 279.0, 2.95e-6, 0.05, 6590.0, 7260.0, 710.0, 1.51, 0.84, 0.78, 0.43),
        (200, 0.028, 0.06, 3.55, 0.48, 0.034, 286.0, 1.45e-6, 0.05, 6610.0, 7290.0, 945.0, 1.70, 0.91, 0.84, 0.46),
        (250, 0.035, 0.05, 3.74, 0.41, 0.038, 291.0, 1.2e-7, 0.04, 6615.0, 7290.0, 1180.0, 1.80, 0.95, 0.87, 0.48),
    ]
    for (
        step, epoch, loss, r_mean, r_std, kl, length, lr, gnorm, mem_a, mem_p, elapsed,
        r_corr, r_fmt, r_reas, r_num
    ) in sample_points:
        steps.append(
            TrainingStepLog(
                step=step,
                epoch=epoch,
                loss=loss,
                reward_mean=r_mean,
                reward_std=r_std,
                kl=kl,
                completion_length=length,
                learning_rate=lr,
                grad_norm=gnorm,
                gpu_memory_allocated_mb=mem_a,
                gpu_memory_peak_mb=mem_p,
                elapsed_seconds=elapsed,
                reward_components={
                    "correctness_reward_func": r_corr,
                    "format_reward_func": r_fmt,
                    "reasoning_structure_reward_func": r_reas,
                    "numeric_answer_reward_func": r_num,
                },
            )
        )

    return TrainingLogsArtifact(
        data_source="illustrative_example",
        manifest=RunManifest(
            run_id="illustrative-example-schema-preview",
            created_at="2026-01-01T00:00:00+00:00",
            model_name="Qwen2.5-3B-GRPO (Example Schema Preview)",
            base_model="unsloth/Qwen2.5-3B-Instruct",
            dataset_name="openai/gsm8k",
            dataset_config="main",
            gpu_name="Illustrative Preview (Not Measured on GPU)",
            gpu_vram_gb=15.0,
            framework_versions={"trl": "0.22.2", "transformers": "4.57.6", "vllm": "0.11.2"},
            grpo_config={
                "learning_rate": 5e-6,
                "num_generations": 6,
                "max_steps": 250,
                "max_seq_length": 1024,
                "optim": "paged_adamw_8bit",
            },
            lora_config={"r": 64, "lora_alpha": 64},
            training_duration_seconds=None,
            total_steps=250,
            adapter_saved=False,
            notes=EXAMPLE_WARNING,
        ),
        steps=steps,
        summary=TrainingLogsSummary(
            total_steps=250,
            initial_reward_mean=0.15,
            final_reward_mean=3.74,
            peak_reward_mean=3.74,
            final_loss=0.05,
            avg_completion_length=256.6,
        ),
    )


def _build_example_pair() -> tuple[dict, dict]:
    raw_pairs = [
        (
            0,
            "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
            "18",
            "Janet has 16 eggs. She uses 3 + 4 = 7 eggs. 16 - 7 = 9 eggs left. 9 * 2 = $18.",
            1.15,
            "<think>\nFirst, calculate total eggs used: 3 + 4 = 7 eggs.\nNext, subtract from 16 eggs: 16 - 7 = 9 eggs remaining.\nTherefore, daily revenue at $2 per egg is 9 * 2 = 18 dollars.\n</think>\n\n<answer>\n18\n</answer>\n",
            1.28,
        ),
        (
            1,
            "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
            "3",
            "<think>Blue is 2 bolts. Half of 2 is 1 bolt of white fiber.</think><answer>2 + 1 = 3 bolts</answer>",
            0.98,
            "<think>\nBlue fiber required = 2 bolts.\nWhite fiber is half as much: 2 / 2 = 1 bolt.\nTotal fiber = 2 + 1 = 3 bolts.\n</think>\n\n<answer>\n3\n</answer>\n",
            1.12,
        ),
    ]

    def _to_model_results(role: str, label: str) -> dict:
        records = []
        corr = inc = strict_c = soft_c = num_c = 0
        len_s = rc_s = 0
        t_s = c_r = f_r = r_r = n_r = tot_r = 0.0
        for idx, q, gt, b_resp, b_t, g_resp, g_t in raw_pairs:
            resp = b_resp if role == "base" else g_resp
            inf_t = b_t if role == "base" else g_t
            ev = evaluate_completion_rewards(resp, gt)
            sc = ev["scores"]
            if ev["is_correct"]:
                corr += 1
            else:
                inc += 1
            strict_c += int(ev["is_strict_format"])
            soft_c += int(ev["is_soft_format"])
            num_c += int(ev["is_numeric"])
            len_s += len(resp)
            rc_s += len(resp) // 2
            t_s += inf_t
            c_r += sc["correctness_reward_func"]
            f_r += sc["format_reward_func"]
            r_r += sc["reasoning_structure_reward_func"]
            n_r += sc["numeric_answer_reward_func"]
            tot_r += ev["total_reward"]
            records.append(
                EvaluationRecord(
                    sample_id=idx,
                    question=q,
                    ground_truth=gt,
                    response=resp,
                    extracted_answer=ev["extracted_answer"],
                    normalized_extracted_answer=ev["normalized_extracted_answer"],
                    is_correct=ev["is_correct"],
                    is_strict_format=ev["is_strict_format"],
                    is_soft_format=ev["is_soft_format"],
                    response_length_chars=len(resp),
                    inference_time_seconds=inf_t,
                    rewards=RewardBreakdown(**sc, total_reward=ev["total_reward"]),
                ).model_dump()
            )
        n = len(raw_pairs)
        return ModelEvaluationResults(
            data_source="illustrative_example",
            evaluated_at="2026-01-01T00:00:00+00:00",
            model_label=label,
            model_role=role,
            total_questions=n,
            correct_answers=corr,
            incorrect_answers=inc,
            accuracy=round(corr / n, 4),
            strict_format_compliance=round(strict_c / n, 4),
            soft_format_compliance=round(soft_c / n, 4),
            numeric_answer_rate=round(num_c / n, 4),
            avg_response_length_chars=round(len_s / n, 2),
            avg_reasoning_chars=round(rc_s / n, 2),
            avg_inference_time_seconds=round(t_s / n, 4),
            total_inference_time_seconds=round(t_s, 4),
            avg_correctness_reward=round(c_r / n, 4),
            avg_format_reward=round(f_r / n, 4),
            avg_reasoning_structure_reward=round(r_r / n, 4),
            avg_numeric_answer_reward=round(n_r / n, 4),
            avg_total_reward=round(tot_r / n, 4),
            records=records,
        ).model_dump()

    base = _to_model_results("base", "unsloth/Qwen2.5-3B-Instruct (Example Baseline)")
    grpo = _to_model_results("grpo", "Qwen2.5-3B-GRPO (Example Post-GRPO)")
    return base, grpo


def get_example_base_results() -> ModelEvaluationResults:
    base, _ = _build_example_pair()
    return ModelEvaluationResults.model_validate(base)


def get_example_grpo_results() -> ModelEvaluationResults:
    _, grpo = _build_example_pair()
    return ModelEvaluationResults.model_validate(grpo)


def get_example_comparison_report() -> ComparisonReportArtifact:
    base, grpo = _build_example_pair()
    report = build_comparison_report(base, grpo)
    report["data_source"] = "illustrative_example"
    return ComparisonReportArtifact.model_validate(report)


def get_example_sample_comparisons() -> SampleComparisonsArtifact:
    base, grpo = _build_example_pair()
    samples = build_sample_comparisons(base, grpo)
    samples["data_source"] = "illustrative_example"
    return SampleComparisonsArtifact.model_validate(samples)
