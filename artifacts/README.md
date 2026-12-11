# ReasonLab AI Artifacts Directory

This directory stores **real training, evaluation, and model artifacts** exported from the Google Colab Tesla T4 GRPO notebook (`colab/ReasonLab_Qwen25_3B_GRPO.ipynb`).

## Expected Files

When you run the Colab notebook and extract `reasonlab_artifacts.zip` here (or upload the JSON files through the ReasonLab AI dashboard), the following files will appear:

- `training_logs.json` — Actual step-by-step GRPO training metrics (`reward`, `loss`, `kl`, `completion_length`, per-reward-function means, hardware & hyperparameter manifest).
- `evaluation_results.json` — Before-vs-after GSM8K test split benchmark metrics for `unsloth/Qwen2.5-3B-Instruct` vs `Qwen2.5-3B-GRPO`.
- `model_comparisons.json` — Side-by-side GSM8K test problems with base model response, GRPO-trained response, extracted answers, and deterministic reward breakdowns.
- `lora_adapter/` — Saved LoRA weights (`adapter_config.json`, `adapter_model.safetensors`, tokenizer files) produced by `model.save_lora(...)`.

> **Integrity Policy:** By default, this folder contains no synthetic or pre-baked training results. Until real Colab artifacts are placed here (or uploaded in the UI), the backend and frontend explicitly report that training has not yet been completed.
