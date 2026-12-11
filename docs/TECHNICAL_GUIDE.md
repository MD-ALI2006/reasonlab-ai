# ReasonLab AI – Technical Documentation

## 1. GRPO Workflow

1. **Initialization**: `UNSLOTH_VLLM_STANDBY=1` enables memory-efficient rollout/training weight sharing on 15 GB Tesla T4 GPUs. `PatchFastRL("GRPO", FastLanguageModel)` patches TRL's `GRPOTrainer` before importing `GRPOConfig` and `GRPOTrainer`.
2. **Base Model & QLoRA**: `unsloth/Qwen2.5-3B-Instruct` is loaded in 4-bit precision (`max_seq_length=1024`, `gpu_memory_utilization=0.6`) with LoRA rank `r=64` across attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and MLP (`gate_proj`, `up_proj`, `down_proj`) projections and `"unsloth"` gradient checkpointing.
3. **Rollout & Advantage Estimation**: At each step, `GRPOTrainer` generates `num_generations` (`4` in `smoke_test`, `6` in `full`) candidate completions per prompt using vLLM, scores each completion via the 4 independent reward functions, and computes group-normalized advantages without a value critic network.
4. **Telemetry Callback**: `GRPOTelemetryCallback` captures step, epoch, policy loss, mean/std reward, per-function rewards, learning rate, KL, completion length, T4 GPU allocated/peak MB, and elapsed seconds into `training_logs.json` and `training_logs.csv`.

---

## 2. Dataset Preprocessing (`training/src/dataset.py`)

- Downloads `openai/gsm8k` (`main` config, `train` and `test` splits).
- Cleans whitespace, extracts ground-truth answers after `####`, and validates numeric parseability with `parse_numeric_decimal` (zero `eval()`). Drops malformed rows and logs `train_dropped_invalid` / `test_dropped_invalid`.
- Normalizes question strings to detect and remove any train-test overlap (`deduplicate_leakage=True`).
- Shuffles with reproducible `seed=3407`, wraps prompts with `SYSTEM_PROMPT` (`<think>` + `<answer>`), and saves `dataset_stats.json`.

---

## 3. Reward Calculation (`training/src/rewards.py`)

- **A. `correctness_reward_func`**: `[-1.0, +2.0]` — Compares canonical `Decimal` values of extracted `<answer>` and ground truth.
- **B. `format_reward_func`**: `[-0.5, +1.0]` — Enforces single `<think>...</think>` followed by `<answer>...</answer>` with trailing-text penalties.
- **C. `reasoning_structure_reward_func`**: `[-0.5, +1.0]` — Rewards arithmetic expressions, step markers, distinct intermediate numbers, and lexical diversity while penalizing empty or repetitive/verbose text.
- **D. `numeric_answer_reward_func`**: `[-0.5, +0.5]` — Verifies clean numeric extraction without `eval()`.
- **E. `combined_reward_func`**: Weighted sum (`[-2.5, +4.5]`) resilient to `None`, empty strings, and `NaN`.

---

## 4. Training Configuration (`training/configs/grpo_qwen25_3b_t4.yaml`)

Single YAML source of truth supporting `run_mode: smoke_test` (`15` steps, `64` train, `10` eval, `num_generations=4`) and `run_mode: full` (`250` steps, full train, `50` eval, `num_generations=6`), `lr=5e-6`, cosine LR schedule, `optim=paged_adamw_8bit`, `max_grad_norm=0.1`, `fp16=not is_bfloat16_supported()`.

---

## 5. Model Evaluation (`training/src/evaluate.py`)

- **Base vs GRPO Parity**: Both `unsloth/Qwen2.5-3B-Instruct` (before) and the saved LoRA adapter (after) are evaluated greedily (`temperature=0.0`, `top_p=1.0`, identical prompts and seed).
- **Missing Model Detection**: `verify_lora_adapter_exists` raises `MissingModelError` if `lora_adapter/` is absent or empty.
- **Honest Verdict**: `build_comparison_report` computes percentage-point deltas and assigns `improved`, `format_only_no_accuracy_gain`, `no_improvement`, or `regressed` strictly from measured numbers.
- **Outputs**: `base_model_results.json`, `grpo_model_results.json`, `comparison_report.json`, and `sample_comparisons.json`.

---

## 6. API Architecture (`backend/app/`)

- **Endpoints**: `/api/health`, `/api/dashboard/summary`, `/api/training/status`, `/api/training/metrics`, `/api/training/history`, `/api/training/import`, `/api/rewards/history`, `/api/rewards/specs`, `/api/rewards/evaluate`, `/api/dataset/statistics`, `/api/model/status`, `/api/model/comparison`, `/api/playground/solve`, `/api/evaluation/run`, `/api/reports/download`.
- **Storage**: `storage_service.py` persists `training_sessions`, `evaluation_records`, and `import_events` in `artifacts/reasonlab.db` (SQLite).
- **Validation & Safety**: Pydantic v2 schemas, CSV header/row validation, zip-slip protection, centralized exception handlers (`exceptions.py`), structured logging (`logging_config.py`), and explicit HTTP `503` when live inference is unavailable.

---

## 7. Frontend Architecture (`frontend/src/`)

- Built with React 18, React Router (`8` routes), Plain CSS (`styles/theme.css`, `styles/index.css` — no Tailwind/Bootstrap/MUI), Recharts, and Lucide React.
- Shared state hook (`useReasonLabData.js`), toast feedback (`useToast.js`), loading skeletons (`Skeleton.jsx`), and explicit `Real Artifacts` vs `Example Schema` mode toggle.

---

## 8. Colab-to-Application Workflow

1. Execute `training/notebooks/ReasonLab_Qwen25_3B_GRPO.ipynb` on Google Colab T4.
2. Download `reasonlab_artifacts.zip`.
3. Upload via `POST /api/training/import` (or **Training Studio / Dashboard → Colab Artifact Manager**).
4. FastAPI validates every JSON/CSV schema, extracts files to `artifacts/`, and syncs run metadata & evaluation summaries to SQLite so all 8 React pages update immediately.
