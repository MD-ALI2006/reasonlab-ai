"""Unit tests for Phase 3 evaluation, missing-model detection, and honest comparison reporting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from training.src.evaluate import (
    MissingModelError,
    build_comparison_report,
    build_sample_comparisons,
    run_model_evaluation,
    save_phase3_evaluation_bundle,
    verify_lora_adapter_exists,
)


def _make_eval_rows():
    return [
        {
            "question_text": "Janet has 16 eggs, eats 3, bakes 4, sells rest at $2. Revenue?",
            "answer": "18",
            "prompt": [{"role": "user", "content": "q0"}],
        },
        {
            "question_text": "A robe takes 2 blue bolts and half white. Total bolts?",
            "answer": "3",
            "prompt": [{"role": "user", "content": "q1"}],
        },
        {
            "question_text": "James sprints 3 times 3 days a week, 60m each. Total meters?",
            "answer": "540",
            "prompt": [{"role": "user", "content": "q2"}],
        },
    ]


class TestPhase3Evaluation(unittest.TestCase):
    def test_missing_lora_adapter_raises_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "missing_lora"
            with self.assertRaises(MissingModelError):
                verify_lora_adapter_exists(missing_dir)

            empty_dir = Path(tmp) / "empty_lora"
            empty_dir.mkdir()
            with self.assertRaises(MissingModelError):
                verify_lora_adapter_exists(empty_dir)

            (empty_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(verify_lora_adapter_exists(empty_dir), empty_dir)

    def test_reproducible_eval_and_honest_improvement(self):
        rows = _make_eval_rows()
        base_outputs = [
            ("Janet makes 18 dollars", 0.8),  # missing <answer> tag -> incorrect
            ("<think>2 + 1 = 3</think><answer>3</answer>", 0.7),  # correct
            ("<think>3 * 3 = 9</think><answer>90</answer>", 0.9),  # wrong
        ]
        grpo_outputs = [
            ("<think>\nStep 1: 16 - 7 = 9.\nStep 2: 9 * 2 = 18.\n</think>\n\n<answer>\n18\n</answer>\n", 1.1),
            ("<think>\n2 / 2 = 1.\n2 + 1 = 3.\n</think>\n\n<answer>\n3\n</answer>\n", 1.0),
            ("<think>\n3 * 3 = 9.\n9 * 60 = 540.\n</think>\n\n<answer>\n540\n</answer>\n", 1.2),
        ]

        base_res = run_model_evaluation(
            rows,
            model_label="base",
            model_role="base",
            generator_fn=lambda _: base_outputs,
        )
        grpo_res = run_model_evaluation(
            rows,
            model_label="grpo",
            model_role="grpo",
            generator_fn=lambda _: grpo_outputs,
        )

        self.assertEqual(base_res["total_questions"], 3)
        self.assertEqual(base_res["correct_answers"], 1)
        self.assertEqual(grpo_res["correct_answers"], 3)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = save_phase3_evaluation_bundle(
                base_results=base_res,
                grpo_results=grpo_res,
                output_dirs=[tmp],
            )
            for fname in (
                "base_model_results.json",
                "grpo_model_results.json",
                "comparison_report.json",
                "sample_comparisons.json",
            ):
                self.assertTrue((Path(tmp) / fname).is_file())

            rep = bundle["comparison_report"]
            self.assertEqual(rep["outcome_verdict"], "improved")
            self.assertAlmostEqual(rep["accuracy_improvement_pp"], 66.67, places=2)
            self.assertEqual(bundle["sample_comparisons"]["outcome_counts"]["improved"], 2)

    def test_honest_reporting_when_grpo_regresses_or_does_not_improve(self):
        rows = _make_eval_rows()
        base_good = [
            ("<think>\n16 - 7 = 9, 9 * 2 = 18\n</think>\n\n<answer>\n18\n</answer>\n", 0.8),
            ("<think>\n2 + 1 = 3\n</think>\n\n<answer>\n3\n</answer>\n", 0.8),
            ("<think>\n9 * 60 = 540\n</think>\n\n<answer>\n540\n</answer>\n", 0.8),
        ]
        grpo_worse = [
            ("<think>\n16 - 7 = 9, 9 * 2 = 18\n</think>\n\n<answer>\n18\n</answer>\n", 0.9),
            ("<think>\nguess\n</think>\n\n<answer>\n999\n</answer>\n", 0.9),
            ("<think>\nguess\n</think>\n\n<answer>\n100\n</answer>\n", 0.9),
        ]

        base_res = run_model_evaluation(rows, model_label="base", model_role="base", generator_fn=lambda _: base_good)
        grpo_res = run_model_evaluation(rows, model_label="grpo", model_role="grpo", generator_fn=lambda _: grpo_worse)

        report = build_comparison_report(base_res, grpo_res)
        samples = build_sample_comparisons(base_res, grpo_res)

        self.assertEqual(report["outcome_verdict"], "regressed")
        self.assertLess(report["accuracy_improvement_pp"], 0.0)
        self.assertIn("decreased", report["honest_explanation"])
        self.assertEqual(samples["outcome_counts"]["regressed"], 2)

    def test_sample_eval_error_handling_does_not_crash(self):
        rows = _make_eval_rows()[:1]

        def _bad_gen(_):
            return [(None, "invalid-time")]  # type: ignore[list-item]

        res = run_model_evaluation(rows, model_label="base", model_role="base", generator_fn=_bad_gen)
        self.assertEqual(res["evaluation_errors"], 1)
        self.assertEqual(res["incorrect_answers"], 1)
        self.assertIsNotNone(res["records"][0]["eval_error"])


if __name__ == "__main__":
    unittest.main()
