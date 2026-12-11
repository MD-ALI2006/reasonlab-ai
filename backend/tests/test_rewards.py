"""Comprehensive unit tests for Phase 2 GRPO prompts, config, and reward functions A–E."""

import unittest

from training.src.config_loader import load_training_config
from training.src.prompts import (
    extract_first_numeric_token,
    extract_hash_answer,
    extract_think_trace,
    extract_xml_answer,
    normalize_numeric_string,
    parse_numeric_decimal,
)
from training.src.rewards import (
    MAX_TOTAL_REWARD,
    MIN_TOTAL_REWARD,
    build_weighted_reward_funcs,
    combined_reward_func,
    correctness_reward_func,
    evaluate_completion_rewards,
    format_reward_func,
    numeric_answer_reward_func,
    reasoning_structure_reward_func,
)


class TestPromptsAndConfig(unittest.TestCase):
    def test_extract_hash_and_tags(self):
        self.assertEqual(extract_hash_answer("9 * 2 = 18\n#### 18"), "18")
        self.assertIsNone(extract_hash_answer("No delimiter here"))

        sample = "<think>\nStep 1: 2 + 2 = 4\n</think>\n\n<answer>\n4\n</answer>\n"
        self.assertEqual(extract_think_trace(sample), "Step 1: 2 + 2 = 4")
        self.assertEqual(extract_xml_answer(sample), "4")
        self.assertEqual(extract_xml_answer("no xml"), "")

    def test_numeric_normalization_without_eval(self):
        self.assertEqual(normalize_numeric_string(" $1,200. "), "1200")
        self.assertEqual(parse_numeric_decimal("$1,200.00"), parse_numeric_decimal("1200"))
        self.assertEqual(parse_numeric_decimal("-0.0"), parse_numeric_decimal("0"))
        self.assertIsNone(parse_numeric_decimal("__import__('os').system('echo x')"))
        self.assertEqual(str(extract_first_numeric_token("Total = 18 dollars")), "18")

    def test_single_yaml_config_profiles(self):
        smoke = load_training_config(mode_override="smoke_test")
        self.assertEqual(smoke["run_mode"], "smoke_test")
        self.assertEqual(smoke["active_profile"]["max_steps"], 15)

        full = load_training_config(mode_override="full")
        self.assertEqual(full["run_mode"], "full")
        self.assertEqual(full["active_profile"]["max_steps"], 250)


class TestPhase2RewardFunctions(unittest.TestCase):
    def test_a_correctness_reward(self):
        good = [[{"role": "assistant", "content": "<think>\nx\n</think>\n\n<answer>\n$1,200.0\n</answer>"}]]
        wrong = [[{"role": "assistant", "content": "<think>\nx\n</think>\n\n<answer>\n99\n</answer>"}]]
        missing = [[{"role": "assistant", "content": "No answer tag"}]]

        self.assertEqual(correctness_reward_func([], good, ["1200"]), [2.0])
        self.assertEqual(correctness_reward_func([], wrong, ["1200"]), [-0.5])
        self.assertEqual(correctness_reward_func([], missing, ["1200"]), [-1.0])

    def test_b_format_reward(self):
        strict = [[{"role": "assistant", "content": "<think>\nStep 1\n</think>\n\n<answer>\n18\n</answer>\n"}]]
        soft_trailing = [[{"role": "assistant", "content": "<think>Step 1</think> <answer>18</answer> extra text"}]]
        dup_tags = [[{"role": "assistant", "content": "<think>a</think><think>b</think><answer>1</answer>"}]]

        self.assertEqual(format_reward_func(strict), [1.0])
        self.assertGreater(format_reward_func(soft_trailing)[0], 0.0)
        self.assertLess(format_reward_func(soft_trailing)[0], 0.4)
        self.assertEqual(format_reward_func(dup_tags), [-0.5])

    def test_c_reasoning_structure_reward_rejects_verbosity_and_empty(self):
        empty_think = [[{"role": "assistant", "content": "<think></think>\n\n<answer>5</answer>"}]]
        good_think = [
            [
                {
                    "role": "assistant",
                    "content": (
                        "<think>\nFirst, 16 - 3 = 13 eggs.\nNext, 13 - 4 = 9 eggs.\n"
                        "Therefore, 9 * 2 = 18 dollars.\n</think>\n\n<answer>\n18\n</answer>\n"
                    ),
                }
            ]
        ]
        repetitive_verbose = [
            [{"role": "assistant", "content": "<think>\n" + ("word " * 400) + "\n</think>\n\n<answer>18</answer>"}]
        ]

        self.assertEqual(reasoning_structure_reward_func(empty_think), [-0.5])
        self.assertEqual(reasoning_structure_reward_func(good_think), [1.0])
        self.assertLess(reasoning_structure_reward_func(repetitive_verbose)[0], 0.0)

    def test_d_numeric_answer_reward(self):
        clean_num = [[{"role": "assistant", "content": "<think>a</think><answer>70,000</answer>"}]]
        unit_num = [[{"role": "assistant", "content": "<think>a</think><answer>70000 dollars</answer>"}]]
        non_num = [[{"role": "assistant", "content": "<think>a</think><answer>cannot solve</answer>"}]]

        self.assertEqual(numeric_answer_reward_func(clean_num), [0.5])
        self.assertEqual(numeric_answer_reward_func(unit_num), [0.15])
        self.assertEqual(numeric_answer_reward_func(non_num), [-0.5])

    def test_e_combined_reward_and_malformed_safety(self):
        perfect = (
            "<think>\nFirst, 16 - 3 = 13.\nNext, 13 - 4 = 9.\nTherefore, 9 * 2 = 18.\n</think>\n\n<answer>\n18\n</answer>\n"
        )
        res_perfect = evaluate_completion_rewards(perfect, "18")
        self.assertTrue(res_perfect["is_correct"])
        self.assertEqual(res_perfect["total_reward"], MAX_TOTAL_REWARD)

        res_malformed = evaluate_completion_rewards(None, "18")  # type: ignore[arg-type]
        self.assertFalse(res_malformed["is_correct"])
        self.assertEqual(res_malformed["total_reward"], MIN_TOTAL_REWARD)

        batch_scores = combined_reward_func(
            [],
            [[{"role": "assistant", "content": perfect}], None, ""],
            ["18", "18", "18"],
        )
        self.assertEqual(batch_scores, [MAX_TOTAL_REWARD, MIN_TOTAL_REWARD, MIN_TOTAL_REWARD])

        weighted_fns = build_weighted_reward_funcs({"correctness": 2.0, "format": 0.5, "reasoning_structure": 1.0, "numeric_answer": 1.0})
        self.assertEqual([fn.__name__ for fn in weighted_fns], [
            "correctness_reward_func",
            "format_reward_func",
            "reasoning_structure_reward_func",
            "numeric_answer_reward_func",
        ])
        self.assertEqual(weighted_fns[0]([], [[{"role": "assistant", "content": perfect}]], ["18"]), [4.0])
        self.assertEqual(weighted_fns[1]([[{"role": "assistant", "content": perfect}]]), [0.5])


if __name__ == "__main__":
    unittest.main()
