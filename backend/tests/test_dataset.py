"""Unit tests for GSM8K dataset cleaning, leakage removal, reproducibility, and stats."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets import Dataset

from training.src.dataset import prepare_gsm8k_datasets


class TestGSM8KDatasetPipeline(unittest.TestCase):
    def _mock_splits(self):
        train_raw = Dataset.from_list([
            {"question": "  Janet has   16 eggs. Sells 9 at $2.  ", "answer": "9 * 2 = 18\n#### 18"},
            {"question": "Broken row without hash", "answer": "no hash delimiter"},
            {"question": "Broken numeric row", "answer": "answer is #### not_a_number"},
            {"question": "Test leak question?", "answer": "10\n#### 10"},
            {"question": "Josh buys house for $80,000, repairs $50,000.", "answer": "#### 70000"},
            {"question": "James runs 3 sprints 3 times a week, 60m each.", "answer": "#### 540"},
        ])
        test_raw = Dataset.from_list([
            {"question": "Test leak question?", "answer": "10\n#### 10"},
            {"question": "A robe takes 2 blue bolts and half white.", "answer": "#### 3"},
        ])
        return train_raw, test_raw

    def test_cleaning_leakage_dedup_and_stats_export(self):
        train_raw, test_raw = self._mock_splits()

        def _fake_load(name, config, split):
            return train_raw if split == "train" else test_raw

        with tempfile.TemporaryDirectory() as tmp:
            stats_path = Path(tmp) / "dataset_stats.json"
            with patch("training.src.dataset.load_dataset", side_effect=_fake_load):
                train_ds, eval_ds, stats = prepare_gsm8k_datasets(
                    seed=3407,
                    max_train_samples=None,
                    n_eval_samples=10,
                    deduplicate_leakage=True,
                    stats_output_path=stats_path,
                )

            self.assertEqual(stats["train_dropped_invalid"], 2)
            self.assertEqual(stats["leakage_overlap_detected"], 1)
            self.assertTrue(stats["leakage_removed"])
            self.assertEqual(len(train_ds), 3)  # 6 raw - 2 invalid - 1 leaked
            self.assertEqual(len(eval_ds), 2)
            self.assertTrue(stats_path.is_file())
            saved = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["final_train_count"], 3)
            self.assertEqual(train_ds[0]["prompt"][0]["role"], "system")
            self.assertIn("<think>", train_ds[0]["prompt"][0]["content"])

    def test_reproducible_shuffling_with_same_seed(self):
        train_raw, test_raw = self._mock_splits()

        def _fake_load(name, config, split):
            return train_raw if split == "train" else test_raw

        with patch("training.src.dataset.load_dataset", side_effect=_fake_load):
            ds1, _, _ = prepare_gsm8k_datasets(seed=3407, deduplicate_leakage=True)
            ds2, _, _ = prepare_gsm8k_datasets(seed=3407, deduplicate_leakage=True)

        self.assertEqual([r["question_text"] for r in ds1], [r["question_text"] for r in ds2])


if __name__ == "__main__":
    unittest.main()
