# Training Pipeline (Google Colab Tesla T4)

This directory contains the actual GRPO reinforcement learning pipeline for **ReasonLab AI**:

- `notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb` — Complete executable Colab T4 notebook using Unsloth, vLLM (`0.11.2`), Transformers (`4.57.6`), and TRL (`0.22.2`).
- `src/` — Modular Python prompt formatters and deterministic rule-based reward functions shared conceptually with the backend verifier.
- `configs/grpo_qwen25_3b_t4.yaml` — Verified T4 hyperparameters and package compatibility pins.
- `datasets/`, `outputs/`, `evaluation/` — Scratch/export locations for Colab runs.
