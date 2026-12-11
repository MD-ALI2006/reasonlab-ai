# ReasonLab AI – Architecture Overview

For deep technical details and the live demonstration script, see:
- [TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md)
- [DEMO_WALKTHROUGH.md](DEMO_WALKTHROUGH.md)

## System Separation

1. **`training/`**: Executed on Google Colab Tesla T4 GPU (`15 GB VRAM`). Uses `unsloth/Qwen2.5-3B-Instruct`, `vllm==0.11.2`, `transformers==4.57.6`, and `trl==0.22.2` to run actual Group Relative Policy Optimization (`GRPOTrainer`) on `openai/gsm8k` and export `reasonlab_artifacts.zip`.
2. **`artifacts/`**: Holds imported Colab outputs (`training_logs.json`, `training_logs.csv`, `dataset_stats.json`, `base_model_results.json`, `grpo_model_results.json`, `comparison_report.json`, `sample_comparisons.json`, `lora_adapter/`, and SQLite `reasonlab.db`).
3. **`backend/`**: FastAPI server (`backend/app/main.py`) with Pydantic v2 validation, SQLite experiment storage, deterministic GRPO reward evaluation, report export, and honest inference status reporting.
4. **`frontend/`**: Light-emerald React dashboard (`react-router-dom`, Plain CSS, Recharts, Lucide) with 8 routed pages and realistic empty states until real Colab artifacts are imported.
