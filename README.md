# ReasonLab AI – Reasoning Reinforcement Learning with GRPO

**SkillCraft Technology AI Engineering Internship – Task 05**

An educational AI engineering platform implementing genuine **Group Relative Policy Optimization (GRPO)** with **Unsloth**, **vLLM**, **Transformers**, and **TRL** on **`unsloth/Qwen2.5-3B-Instruct`** and **`openai/gsm8k`**, paired with a **FastAPI** backend and a light-emerald **React** research dashboard.

---

## 1. Project Overview

**ReasonLab AI** bridges real reinforcement learning post-training on a free **Google Colab Tesla T4 GPU** with an interactive full-stack research dashboard. Instead of hiding RL behind simulated loops or fabricated charts, the system separates GPU training (`training/`), verifiable artifacts (`artifacts/`), experiment storage & APIs (`backend/`), and interactive visualization (`frontend/`).

---

## 2. Problem Statement

Instruction-tuned small language models (such as 3B-parameter models) often skip intermediate arithmetic steps or produce inconsistent answer formatting on multi-step mathematical word problems. Traditional Proximal Policy Optimization (PPO) requires a separate critic/value model of similar size to the policy, exceeding the 15 GB VRAM budget of a free Google Colab Tesla T4 GPU.

---

## 3. Objectives

1. Implement genuine **GRPO** post-training on `unsloth/Qwen2.5-3B-Instruct` within a free 15 GB Tesla T4 GPU using Unsloth 4-bit QLoRA and vLLM rollouts.
2. Design deterministic, rule-based reward functions (`A–E`) without `eval()` or learned reward models.
3. Enforce clean, user-visible `<think>...</think>` and `<answer>...</answer>` formatting on GSM8K problems.
4. Perform reproducible, greedy (`temperature=0.0`) Before-vs-After evaluation on held-out GSM8K test problems and report outcomes honestly—even when accuracy does not improve.
5. Expose telemetry, SQLite experiment history, reward verification, and model comparison through a responsive FastAPI + React (Plain CSS + Recharts) web application.

---

## 4. Key Features

- **Genuine Unsloth + TRL GRPO Pipeline**: Verified `vllm==0.11.2`, `transformers==4.57.6`, `trl==0.22.2`, `PatchFastRL("GRPO", FastLanguageModel)`, and `UNSLOTH_VLLM_STANDBY=1` for free Colab T4 GPUs.
- **Deterministic Rule-Based Rewards (A–E)**: Correctness, Format, Reasoning Structure (anti-verbosity), Numeric Answer, and Weighted Combined Reward.
- **Honest Evaluation & Comparison Engine**: Outputs `base_model_results.json`, `grpo_model_results.json`, `comparison_report.json`, and `sample_comparisons.json` with percentage-point deltas and data-driven verdicts.
- **Colab Artifact Importer & SQLite Store**: Validates `.zip`, `.json`, and `.csv` exports from Colab and persists training sessions and evaluation records in `artifacts/reasonlab.db`.
- **8-Page Light Emerald React Research UI**: Dashboard, Training Studio, Reasoning Playground, Model Comparison, Reward Analytics, Dataset Explorer, Training History, and About Project—with explicit separation between real artifacts and optional illustrative schema previews.

---

## 5. Technology Stack

| Layer | Technologies |
| --- | --- |
| **AI Training (Colab T4)** | Python, PyTorch, Unsloth, vLLM (`0.11.2`), Transformers (`4.57.6`), TRL (`0.22.2`), Datasets, PyYAML |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, SQLite (`sqlite3`), Python `unittest` |
| **Frontend UI** | React 18, React Router DOM, Plain CSS (custom emerald/mint theme), Recharts, Lucide React, Vite |

---

## 6. System Architecture

```text
Google Colab (Tesla T4 GPU)
  └─ training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb
       ├─ Before-GRPO Eval (base_model_results.json)
       ├─ GRPOTrainer + Deterministic Rewards A–E (training_logs.json, training_logs.csv)
       ├─ Saved LoRA + Tokenizer (lora_adapter/)
       └─ After-GRPO Eval (grpo_model_results.json, comparison_report.json, sample_comparisons.json)
                │
                ▼  Export reasonlab_artifacts.zip
Local Application (FastAPI + SQLite + React)
  ├─ POST /api/training/import ──► Validates schemas ──► artifacts/ + SQLite (reasonlab.db)
  ├─ FastAPI Routers (/api/dashboard, /api/training, /api/rewards, /api/dataset, /api/model, /api/playground, /api/evaluation, /api/reports)
  └─ React Frontend (8 pages, Plain CSS + Recharts)
```

---

## 7. Group Relative Policy Optimization (GRPO)

Unlike PPO, **GRPO** eliminates the separate critic network. For each prompt $q$, the current policy generates a group of $G$ candidate completions $\{o_1, \dots, o_G\}$. Each completion receives a scalar deterministic reward $r_i$, and its relative advantage is computed within the group:

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}$$

Completions outperforming the group average are reinforced while underperforming completions are suppressed, stabilized by a KL-divergence penalty against the reference policy.

---

## 8. Deterministic Reward Functions

All reward functions in `training/src/rewards.py` are pure Python rules (zero `eval()`):

| ID | Function | Range | Behavior |
| --- | --- | --- | --- |
| **A** | `correctness_reward_func` | `[-1.0, +2.0]` | `+2.0` on canonical `Decimal` match with ground truth; `-0.5` if wrong; `-1.0` if missing `<answer>` |
| **B** | `format_reward_func` | `[-0.5, +1.0]` | `+1.0` for strict `<think>...</think>\n\n<answer>...</answer>`; `+0.4` soft order (minus trailing penalty); `-0.5` malformed |
| **C** | `reasoning_structure_reward_func` | `[-0.5, +1.0]` | Rewards arithmetic equations, step markers, and lexical diversity; penalizes empty or verbose/repetitive filler |
| **D** | `numeric_answer_reward_func` | `[-0.5, +0.5]` | `+0.5` for clean normalized number; `+0.15` if extracted from unit text; `-0.5` if non-numeric |
| **E** | `combined_reward_func` | `[-2.5, +4.5]` | Weighted sum of A–D (`1.0` each by default) with `NaN`/`None` malformed-input protection |

> **Important Note:** The `<think>` section is an explicitly generated, user-visible mathematical explanation field—not a claim that the application can access a model's private internal thoughts.

---

## 9. Dataset & Model Information

- **Dataset**: `openai/gsm8k` (`main` configuration) — grade-school mathematical word problems (`7,473` train / `1,319` test raw splits) cleaned, `####` ground-truth extracted, validated for numeric parseability, and deduplicated against train-test question overlap using reproducible `seed=3407`.
- **Model**: `unsloth/Qwen2.5-3B-Instruct` loaded in 4-bit quantization with LoRA (`r=64`, `lora_alpha=64`, `use_gradient_checkpointing="unsloth"`, `max_seq_length=1024`).

---

## 10. Installation & Startup Instructions

### Backend Setup (FastAPI)

```powershell
# From ReasonLab-AI/
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt

# Start FastAPI server
uvicorn backend.app.main:app --reload --port 8000
```

- Health check: `http://127.0.0.1:8000/api/health`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### Frontend Setup (React + Vite)

```powershell
# In a second terminal from ReasonLab-AI/frontend/
cd frontend
npm install
npm run dev
```

- Dashboard URL: `http://localhost:5173` (Vite proxies `/api/*` and `/health` to `http://127.0.0.1:8000`).

---

## Training Results (real run, Kaggle free Tesla T4)

The run of record is Kaggle kernel `mohammedalifarooq/reasonlab-grpo-qwen25-3b-t4` (version 4). It trained for 250 GRPO steps in 120.8 minutes, with LoRA r=64 and 4 generations per prompt. The same notebook was also run on Google Colab, but Colab's free tier reclaimed that runtime at step 153 (see `training/COLAB_RUN_LOG.md`).

**Full report with the reward curve and before/after reasoning samples: [`docs/GRPO_TRAINING_REPORT.md`](docs/GRPO_TRAINING_REPORT.md)**

![GRPO reward progression](docs/assets/reward_progression.png)

| Metric (50 held-out GSM8K test questions, greedy decoding) | Before GRPO | After GRPO | Δ |
|---|---|---|---|
| Exact-match accuracy | 74.0% | 78.0% | +4.0 pp |
| Strict `<think>…</think><answer>…</answer>` format | 60.0% | 98.0% | +38.0 pp |
| Mean total reward (max 4.5) | 2.84 | 3.68 | +0.84 |
| Mean response length | 934 chars | 532 chars | −401 |

The mean training reward rose from 2.77 over the first 25 steps to 3.93 over the last 25. During training, the `<think>` reasoning moved from long, LaTeX-heavy derivations to short numbered steps. The evaluation uses one seed and 50 questions, so the +4 pp accuracy change is within noise. The format gain is clear.

**Where everything is**
- Artifacts: `artifacts/`, including the trained LoRA adapter in `artifacts/lora_adapter/`.
- Raw Kaggle log: `training/kaggle/run_v4/`.
- Timelines of both runs: `training/KAGGLE_RUN_LOG.md` and `training/COLAB_RUN_LOG.md`.
- To rebuild the report: `python training/generate_report.py`.

### Running on Kaggle (CLI)

1. Build the notebook: `python training/kaggle/build_kaggle_notebook.py <kaggle-username>`. This writes `training/kaggle/ReasonLab_GRPO_Kaggle_T4.ipynb` and `kernel-metadata.json`.
2. Push it to a T4: `kaggle kernels push -p training/kaggle --accelerator NvidiaTeslaT4`.
3. Check progress: `kaggle kernels status <user>/reasonlab-grpo-qwen25-3b-t4`.
4. Fetch the results: `kaggle kernels output <user>/reasonlab-grpo-qwen25-3b-t4 -p <empty-folder>`.
5. Unzip `reasonlab_artifacts.zip` into `artifacts/`.

---

## 11. Google Colab Training & Artifact Import Instructions

1. Upload `training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb` to **Google Colab**.
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Run Sections **1–7** to verify the T4 GPU, install `vllm==0.11.2`, `transformers==4.57.6`, and `trl==0.22.2`, prepare GSM8K, and pass pre-training reward assertions.
4. Keep `RUN_MODE = "smoke_test"` (`15` steps) in **Section 8** first to verify end-to-end execution, then switch to `RUN_MODE = "full"` (`250` steps).
5. Run Sections **8–13** to complete training, run Base-vs-GRPO evaluation, and download `reasonlab_artifacts.zip`.
6. Open the React dashboard → **Dashboard** or **Training Studio** → drag and drop `reasonlab_artifacts.zip` into **Colab Artifact Manager** (or extract directly into `artifacts/`).

---

## 12. Evaluation & Automated Testing

```powershell
# Run all 24 backend, reward, dataset, evaluation, and inference tests
python -m unittest discover -s backend/tests -v

# Build production React bundle
cd frontend
npm run build
```

You can also recompute comparisons from imported `base_model_results.json` and `grpo_model_results.json` via `POST /api/evaluation/run` or the **Recompute** button on the **Model Comparison** page, and export reports via `GET /api/reports/download?format=markdown`.

---

## 13. Screenshots

*Capture screenshots after launching the local dashboard and importing your completed Google Colab T4 artifacts (never use synthetic screenshots as real training results):*

- `docs/screenshots/dashboard.png` — Overview metrics, reward trajectory, and SQLite experiment activity.
- `docs/screenshots/playground.png` — Mathematical challenge presets and deterministic reward verifier.
- `docs/screenshots/model-comparison.png` — Side-by-side Base vs GRPO responses and percentage-point deltas.
- `docs/screenshots/reward-analytics.png` — Recharts curves for total reward, components, loss, and GPU memory.

---

## 14. Limitations

- Free Google Colab T4 sessions (`15 GB` VRAM and session time caps) restrict `max_seq_length` (`1024`) and the number of full-epoch RL steps (`250` steps default in `full` profile).
- Local machines without a CUDA GPU cannot run live 3B model generation locally; in that state, the Reasoning Playground reports HTTP `503 Model Not Ready` rather than fabricating answers.

---

## 15. Future Enhancements

- Multi-seed GRPO hyperparameter sweeps (`num_generations=8`, cosine vs linear LR) and larger held-out evaluation slices (`500+` GSM8K test problems).
- Optional symbolic/fraction equivalence verifier (e.g., `1/2` vs `0.5`) alongside `Decimal` normalization.
- Support for MATH and OlympiadBench datasets using the same modular reward interface.
