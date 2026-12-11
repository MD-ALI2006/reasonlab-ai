# ReasonLab AI – Internship Demonstration Walkthrough

Use this 10-step workflow during the live SkillCraft Technology internship demonstration:

1. **Step 1 – Open ReasonLab AI Dashboard (`http://localhost:5173`)**:
   Show the clean light-emerald dashboard, honest pre-training state (or imported telemetry), and the 8 sidebar modules.
2. **Step 2 – Explain Qwen2.5-3B & GSM8K Dataset**:
   Open **Dataset Explorer** (`/datasets`) to show `openai/gsm8k`, train/test counts, leakage deduplication, `SYSTEM_PROMPT`, and `####` ground-truth extraction.
3. **Step 3 – Open the GRPO Colab Notebook**:
   Open `training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb` and highlight the verified T4 setup (`vllm==0.11.2`, `transformers==4.57.6`, `trl==0.22.2`, `PatchFastRL("GRPO", FastLanguageModel)`, `load_in_4bit=True`).
4. **Step 4 – Demonstrate Reward Function Testing**:
   Show Section 7 of the notebook AND open **Reasoning Playground** (`/playground`) to test candidate `<think>`/`<answer>` completions live against the deterministic Python reward functions A–E (`test_rewards.py` + live API verifier).
5. **Step 5 – Execute Training on a Free T4 GPU**:
   Explain `RUN_MODE = "smoke_test"` (`15` steps) vs `RUN_MODE = "full"` (`250` steps) in Section 8 of the Colab notebook running on Google Colab Tesla T4.
6. **Step 6 – Show Actual Reward Progression**:
   Show Section 10 Matplotlib plots in Colab and **Reward Analytics** (`/reward-analytics`) in React (Total Reward, Correctness, Format, Reasoning Structure, Loss/KL, and T4 GPU memory).
7. **Step 7 – Evaluate Base and Trained Models**:
   Explain Section 9 (Base zero-shot eval) and Section 11 (Post-GRPO LoRA eval) running with identical greedy decoding (`temperature=0.0`) on held-out GSM8K test problems.
8. **Step 8 – Export Model & Evaluation Results**:
   Show Section 12 & 13 producing `training_logs.json`, `training_logs.csv`, `dataset_stats.json`, `base_model_results.json`, `grpo_model_results.json`, `comparison_report.json`, `sample_comparisons.json`, and `lora_adapter/` inside `reasonlab_artifacts.zip`.
9. **Step 9 – Import Results into ReasonLab AI**:
   Upload `reasonlab_artifacts.zip` in **Training Studio** (`/training-studio`) or **Dashboard** (`/`) and verify SQLite experiment persistence in **Training History** (`/history`).
10. **Step 10 – Demonstrate Reasoning Playground & Model Comparison**:
    Open **Model Comparison** (`/comparisons`) to inspect percentage-point deltas, honest verdict explanation, and side-by-side Base vs GRPO cards; then demonstrate **Reasoning Playground** (`/playground`) and export a report (`GET /api/reports/download?format=markdown`).
