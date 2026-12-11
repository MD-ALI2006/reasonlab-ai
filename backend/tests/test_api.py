"""End-to-end in-process ASGI integration tests for all Phase 4 FastAPI endpoints."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from urllib.parse import urlencode
from uuid import uuid4

from backend.app.main import app
from backend.app.services.example_service import (
    get_example_base_results,
    get_example_comparison_report,
    get_example_grpo_results,
    get_example_sample_comparisons,
    get_example_training_logs,
)


def _asgi_request(
    method: str,
    path: str,
    *,
    query: dict[str, str] | None = None,
    json_body: dict | None = None,
    raw_body: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
    expect_json: bool = True,
) -> tuple[int, dict | str]:
    body = raw_body
    req_headers: list[tuple[bytes, bytes]] = list(headers or [])
    if json_body is not None:
        body = json.dumps(json_body).encode("utf-8")
        req_headers.append((b"content-type", b"application/json"))
    req_headers.append((b"content-length", str(len(body)).encode("ascii")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": urlencode(query or {}).encode("ascii"),
        "headers": req_headers,
        "client": ("127.0.0.1", 0),
        "server": ("testserver", 80),
    }

    sent_body = False
    status_code = 500
    response_chunks: list[bytes] = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            response_chunks.append(message.get("body", b""))

    asyncio.run(app(scope, receive, send))
    raw = b"".join(response_chunks).decode("utf-8")
    if not expect_json:
        return status_code, raw
    return status_code, json.loads(raw) if raw else {}


def _build_multipart_body(files: list[tuple[str, str, bytes]]) -> tuple[bytes, bytes]:
    boundary = f"----ReasonLabBoundary{uuid4().hex}"
    parts: list[bytes] = []
    for field_name, filename, content in files:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: application/json\r\n\r\n".encode("utf-8")
            + content
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}".encode("ascii")


class TestReasonLabPhase4API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        os.environ["REASONLAB_ARTIFACTS_DIR"] = cls.temp_dir.name
        os.environ.pop("REASONLAB_COLAB_INFERENCE_URL", None)

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("REASONLAB_ARTIFACTS_DIR", None)
        cls.temp_dir.cleanup()

    def test_01_health_and_dashboard_empty_state(self):
        code, health = _asgi_request("GET", "/api/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["database_ready"])

        code, dash = _asgi_request("GET", "/api/dashboard/summary", query={"mode": "real"})
        self.assertEqual(code, 200)
        self.assertEqual(dash["training_status"], "not_started")
        self.assertEqual(dash["data_source"], "unavailable")
        self.assertIsNone(dash["latest_reward"])
        self.assertIsNone(dash["evaluation_accuracy"])

    def test_02_training_rewards_dataset_and_model_when_untrained(self):
        code, ts = _asgi_request("GET", "/api/training/status")
        self.assertEqual(code, 200)
        self.assertFalse(ts["training_completed"])

        code, tm = _asgi_request("GET", "/api/training/metrics", query={"mode": "real"})
        self.assertEqual(code, 200)
        self.assertFalse(tm["available"])

        code, rh = _asgi_request("GET", "/api/rewards/history", query={"mode": "real"})
        self.assertEqual(code, 200)
        self.assertFalse(rh["available"])
        self.assertEqual(len(rh["reward_functions"]), 4)

        code, ds = _asgi_request("GET", "/api/dataset/statistics")
        self.assertEqual(code, 200)
        self.assertFalse(ds["stats_available"])
        self.assertGreaterEqual(ds["sample_count"], 5)

        code, ms = _asgi_request("GET", "/api/model/status")
        self.assertEqual(code, 200)
        self.assertFalse(ms["model_ready"])

        code, mc = _asgi_request("GET", "/api/model/comparison", query={"mode": "real"})
        self.assertEqual(code, 200)
        self.assertFalse(mc["available"])

    def test_03_playground_solve_honesty_and_explicit_demo_mode(self):
        code, unavail = _asgi_request(
            "POST",
            "/api/playground/solve",
            json_body={"question": "What is 10 + 5?", "ground_truth": "15", "use_demo_mode": False},
        )
        self.assertEqual(code, 503)
        self.assertFalse(unavail["model_ready"])
        self.assertEqual(unavail["source"], "unavailable")
        self.assertIsNone(unavail["extracted_answer"])

        code, demo = _asgi_request(
            "POST",
            "/api/playground/solve",
            json_body={"question": "What is 10 + 5?", "ground_truth": "15", "use_demo_mode": True},
        )
        self.assertEqual(code, 200)
        self.assertFalse(demo["model_ready"])
        self.assertEqual(demo["source"], "explicit_demo_preview")
        self.assertIn("ILLUSTRATIVE EXAMPLE ONLY", demo["warning"])
        self.assertEqual(demo["extracted_answer"], "15")

    def test_04_evaluation_run_and_report_download_require_real_artifacts(self):
        code, eval_err = _asgi_request("POST", "/api/evaluation/run")
        self.assertEqual(code, 404)
        self.assertEqual(eval_err["error"], "evaluation_artifacts_missing")

        code, rep_err = _asgi_request("GET", "/api/reports/download")
        self.assertEqual(code, 404)
        self.assertEqual(rep_err["error"], "report_unavailable")

    def test_05_colab_import_sqlite_history_eval_run_and_report_download(self):
        logs_obj = get_example_training_logs().model_dump()
        logs_obj["data_source"] = "real_colab_training"
        base_obj = get_example_base_results().model_dump()
        base_obj["data_source"] = "real_colab_evaluation"
        grpo_obj = get_example_grpo_results().model_dump()
        grpo_obj["data_source"] = "real_colab_evaluation"
        report_obj = get_example_comparison_report().model_dump()
        report_obj["data_source"] = "real_colab_evaluation"
        comp_obj = get_example_sample_comparisons().model_dump()
        comp_obj["data_source"] = "real_colab_evaluation"
        stats_obj = {
            "dataset_name": "openai/gsm8k",
            "dataset_config": "main",
            "seed": 3407,
            "raw_train_count": 7473,
            "raw_test_count": 1319,
            "leakage_overlap_detected": 0,
            "leakage_removed": False,
            "final_train_count": 7473,
            "final_eval_count": 50,
        }

        body, content_type = _build_multipart_body([
            ("files", "training_logs.json", json.dumps(logs_obj).encode("utf-8")),
            ("files", "dataset_stats.json", json.dumps(stats_obj).encode("utf-8")),
            ("files", "base_model_results.json", json.dumps(base_obj).encode("utf-8")),
            ("files", "grpo_model_results.json", json.dumps(grpo_obj).encode("utf-8")),
            ("files", "comparison_report.json", json.dumps(report_obj).encode("utf-8")),
            ("files", "sample_comparisons.json", json.dumps(comp_obj).encode("utf-8")),
        ])
        code, imp = _asgi_request(
            "POST",
            "/api/training/import",
            raw_body=body,
            headers=[(b"content-type", content_type)],
        )
        self.assertEqual(code, 200)
        self.assertEqual(imp["status"], "imported")
        self.assertEqual(len(imp["saved_files"]), 6)

        # SQLite training & evaluation history populated
        code, hist = _asgi_request("GET", "/api/training/history")
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(hist["training_sessions"]), 1)
        self.assertGreaterEqual(len(hist["evaluation_records"]), 1)

        # Dashboard summary reflects imported real artifacts
        code, dash = _asgi_request("GET", "/api/dashboard/summary", query={"mode": "real"})
        self.assertEqual(code, 200)
        self.assertEqual(dash["training_status"], "completed")
        self.assertIsNotNone(dash["latest_reward"])
        self.assertIsNotNone(dash["dataset_statistics"])

        # Recompute evaluation from base_model_results & grpo_model_results
        code, eval_run = _asgi_request("POST", "/api/evaluation/run")
        self.assertEqual(code, 200)
        self.assertEqual(eval_run["status"], "completed")

        # Downloadable reports (JSON & Markdown)
        code, json_rep = _asgi_request("GET", "/api/reports/download", query={"format": "json"})
        self.assertEqual(code, 200)
        self.assertIn("comparison_report", json_rep)

        code, md_rep = _asgi_request(
            "GET", "/api/reports/download", query={"format": "markdown"}, expect_json=False
        )
        self.assertEqual(code, 200)
        self.assertIn("# ReasonLab AI", md_rep)

        # Clean reset clears files and SQLite rows
        code, reset = _asgi_request("DELETE", "/api/artifacts/reset")
        self.assertEqual(code, 200)
        _, hist_after = _asgi_request("GET", "/api/training/history")
        self.assertEqual(len(hist_after["training_sessions"]), 0)


if __name__ == "__main__":
    unittest.main()
