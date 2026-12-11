"""Integration tests for Colab ZIP/CSV import validation, local LoRA loading, and inference errors."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from backend.app.core.exceptions import AppError
from backend.app.services.artifact_service import (
    get_artifact_status,
    reset_artifacts,
    save_uploaded_artifact_file,
)
from backend.app.services.example_service import (
    get_example_base_results,
    get_example_comparison_report,
    get_example_grpo_results,
    get_example_sample_comparisons,
    get_example_training_logs,
)
from backend.app.services.inference_service import (
    get_inference_status,
    load_local_lora_model,
    run_local_adapter_generation,
)
from backend.app.services.playground_service import solve_math_question


class TestColabImportAndInference(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        os.environ["REASONLAB_ARTIFACTS_DIR"] = self.temp_dir.name
        os.environ.pop("REASONLAB_COLAB_INFERENCE_URL", None)

    def tearDown(self):
        os.environ.pop("REASONLAB_ARTIFACTS_DIR", None)
        os.environ.pop("REASONLAB_COLAB_INFERENCE_URL", None)
        self.temp_dir.cleanup()

    def test_zip_bundle_import_with_csv_and_lora_adapter(self):
        buf = io.BytesIO()
        logs = get_example_training_logs().model_dump()
        logs["data_source"] = "real_colab_training"
        base = get_example_base_results().model_dump()
        base["data_source"] = "real_colab_evaluation"
        grpo = get_example_grpo_results().model_dump()
        grpo["data_source"] = "real_colab_evaluation"
        rep = get_example_comparison_report().model_dump()
        rep["data_source"] = "real_colab_evaluation"
        comp = get_example_sample_comparisons().model_dump()
        comp["data_source"] = "real_colab_evaluation"

        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("training_logs.json", json.dumps(logs))
            zf.writestr("training_logs.csv", "step,reward_mean,loss\n1,0.15,0.41\n25,0.92,0.29\n")
            zf.writestr("base_model_results.json", json.dumps(base))
            zf.writestr("grpo_model_results.json", json.dumps(grpo))
            zf.writestr("comparison_report.json", json.dumps(rep))
            zf.writestr("sample_comparisons.json", json.dumps(comp))
            zf.writestr("lora_adapter/adapter_config.json", json.dumps({"r": 64, "lora_alpha": 64}))

        res = save_uploaded_artifact_file("reasonlab_artifacts.zip", buf.getvalue())
        self.assertEqual(len(res["saved_files"]), 7)

        status = get_artifact_status()
        self.assertTrue(status["training_completed"])
        self.assertTrue(status["files"]["training_logs_csv"])
        self.assertTrue(status["files"]["lora_adapter"])

        inf_status = get_inference_status()
        self.assertTrue(inf_status["adapter_present"])
        reset_artifacts()

    def test_rejects_invalid_csv_and_zip_slip(self):
        with self.assertRaises(AppError):
            save_uploaded_artifact_file("training_logs.csv", b"col_a,col_b\n1,2\n")

        bad_zip = io.BytesIO()
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../escape.json", "{}")
        with self.assertRaises(AppError):
            save_uploaded_artifact_file("bad.zip", bad_zip.getvalue())

    def test_missing_local_lora_raises_explicit_error(self):
        with self.assertRaises(FileNotFoundError):
            load_local_lora_model(Path(self.temp_dir.name) / "lora_adapter")

    def test_prompt_formatting_generation_and_answer_extraction(self):
        class FakeTensor:
            def __init__(self, data):
                self._data = data
                self.shape = (1, len(data[0]))

            def to(self, _device):
                return self

        class FakeInputs(dict):
            pass

        class FakeTokenizer:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return f"SYS:{messages[0]['content']}|USR:{messages[1]['content']}"

            def __call__(self, text, return_tensors="pt"):
                inp = FakeInputs({"input_ids": FakeTensor([[1, 2, 3]])})
                return inp

            def decode(self, ids, skip_special_tokens=True):
                return "<think>\n2 + 2 = 4.\n</think>\n\n<answer>\n4\n</answer>\n"

        class FakeModel:
            device = "cpu"

            def generate(self, **kwargs):
                return [[1, 2, 3, 10, 11, 12]]

        lora_dir = Path(self.temp_dir.name) / "lora_adapter"
        lora_dir.mkdir()
        (lora_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

        fake_torch = type("FakeTorch", (), {
            "cuda": type("C", (), {"is_available": staticmethod(lambda: False)})(),
            "no_grad": staticmethod(lambda: type("NG", (), {"__enter__": lambda s: None, "__exit__": lambda s, *a: None})()),
        })()

        with patch.dict("sys.modules", {"torch": fake_torch}):
            with patch("backend.app.services.inference_service.load_local_lora_model", return_value=(FakeModel(), FakeTokenizer())):
                out = run_local_adapter_generation("What is 2 + 2?", lora_dir)

        self.assertEqual(out["extracted_answer"], "4")
        self.assertIn("2 + 2 = 4", out["explanation"])

    def test_remote_colab_endpoint_error_handled_cleanly(self):
        import asyncio

        os.environ["REASONLAB_COLAB_INFERENCE_URL"] = "http://127.0.0.1:59999"
        with patch("backend.app.services.playground_service.requests.post", side_effect=ConnectionError("refused")):
            res = asyncio.run(solve_math_question(question="What is 5 + 5?", ground_truth="10"))
        self.assertFalse(res["model_ready"])
        self.assertEqual(res["source"], "unavailable")
        self.assertIn("Live Colab endpoint failed", res["warning"])


if __name__ == "__main__":
    unittest.main()
