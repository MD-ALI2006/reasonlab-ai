# Kaggle GRPO Run Log (Task 05)

Kernel: `mohammedalifarooq/reasonlab-grpo-qwen25-3b-t4` (private) — https://www.kaggle.com/code/mohammedalifarooq/reasonlab-grpo-qwen25-3b-t4
Notebook source: `training/kaggle/ReasonLab_GRPO_Kaggle_T4.ipynb` (built by `training/kaggle/build_kaggle_notebook.py`)
Controlled from this PC with the Kaggle CLI 2.2.5 (`kaggle kernels push / status / logs / output`).
Times are local (IST).

## Why Kaggle
The Colab run (see `COLAB_RUN_LOG.md`) reached step ~38/250 with reward rising 2.4 → ~3.5–4.0, but the browser lost its
connection to the Colab runtime at 15:03 and could not reconnect, so progress and outputs could not be read back.
Kaggle runs the notebook as a batch job and exposes status, logs and output files through its API.

| Time (IST) | Event |
|---|---|
| 15:28 | Installed Kaggle CLI 2.2.5 |
| 15:30 | Built Kaggle notebook: single T4 (`CUDA_VISIBLE_DEVICES=0`), `/kaggle/working` paths, uv/pip installs, plain-text `[GRPO] step …` progress lines + `progress.jsonl`, tqdm disabled for readable logs |
| 15:31 | Signed in to Kaggle (Google account); created API credentials → `C:\Users\Farooq\.kaggle\kaggle.json` (moved without reading); CLI authenticated as `mohammedalifarooq` |
| 15:33 | `kaggle kernels push` → version 1 started |
| 15:34 | **Version 1 failed**: `FileNotFoundError: 'nvidia-smi'` → no GPU was attached. Cause: Kaggle account is not phone-verified (Kaggle requires phone verification for GPU and internet). Waiting for phone verification, then re-push |
| 15:37 | Account phone-verified by user → `kaggle kernels push` **version 2** (accelerator NvidiaTeslaT4) |
| 15:38 | Session assigned **GPU T4 x2** (notebook pins GPU 0). `Tesla T4 detected: True`, Python 3.13.16 |
| 15:39 | Dependencies installed in ~90 s: torch 2.9.0, vllm 0.11.2, transformers 4.57.6, trl 0.22.2; `training/src` unpacked; Unsloth loading model |
| 15:41 | **Version 2 failed** while vLLM loaded the model: `ImportError: cannot import name '_adapt_possessive' from 'packaging.version'`. Cause: the install upgraded `packaging` on disk after the kernel had already imported the old `packaging.version`, so old+new submodules got mixed |
| 15:43 | **Fix**: install cell now purges cached `packaging*` modules from `sys.modules` after installing (prints the loaded version). Rebuilt and pushed **version 3** |
| 15:39–15:48 | Version 3 **QUEUED** for 9+ min waiting for a T4 x2 machine. Active Events shows only this one session (v1/v2 are finished/failed, nothing of ours is blocking) → Kaggle-side GPU capacity wait; notebook has not started yet |
| note | `kaggle kernels logs` returns nothing while a batch run is in progress, so live progress is read from the kernel's web Logs tab; the CLI watcher reports status changes and pulls full logs/outputs at the end |
| 15:50 | User asked for Kaggle + Colab in parallel. Re-pushed as **version 4** (same notebook as v3, packaging fix) |
| 15:50–16:08 | v4 still **QUEUED** for a T4 (18+ min). Colab copy of the same notebook meanwhile got a T4 and passed model loading, confirming the packaging fix |
| 18:08 | Found both v3 and v4 sitting in the queue (v3 had not been cancelled before the v4 push) → **stopped v3** from Active Events; v4 remains queued |
| ~18:35 | **v4 left the queue → RUNNING** on GPU T4 x2 (after ~2 h 45 min queued) |
| 18:37 | Install done (95 s), packaging fix OK, model loaded with vLLM — no ImportError this time |
| 18:45 | Baseline eval: accuracy **0.74**, avg total reward **2.841** |
| 18:47 | **GRPO training started**; steps 1–3 rewards 1.30 / 0.98 / 3.23, ETA ~3.7 h at start (speeds up after warm-up). Running in parallel with Colab run 3 |
| 19:00 | step 20/250 · recent rewards 3.2–3.5 · ETA ~2.6 h. (Colab run 3 at step 46 in parallel) |
| 19:16 | step 49/250 · step 48 hit the max 4.5 on all generations · ~35 s/step, ETA ~2 h |
| 19:32 | step 83/250 · step 75 max reward 4.5 · ETA ~1.5 h |
| 19:46 | step 111/250 · several steps at max 4.5 (105, 111) · ETA ~75 min |
| 19:57 | Colab run 3 was terminated by Colab at step 153 → Kaggle v4 is now the run of record (step 137/250, ETA ~58 min) |
| 20:08 | step 160/250 · 25-step window means **2.77 → 3.69 → 3.43 → 3.60 → 4.13 → 3.97** · ETA ~46 min |
| 20:25 | **step 200/250 (80%)** · recent steps mostly 4.1–4.45 · ETA ~25 min, then post-training eval + export |
| 20:47 | ✅ **GRPO training finished: 250/250 steps in 7249 s (2 h 01 m)**; step 250 reward 4.5 (all generations max). Now: save LoRA → post-training eval → export |
| 21:01 | ✅ **Kernel v4 COMPLETE.** Post-training eval (50 held-out GSM8K test Qs, greedy): accuracy **74% → 78%** (+4 pp), strict `<think>/<answer>` format **60% → 98%** (+38 pp), avg total reward **2.84 → 3.68**, response length 934 → 532 chars. Outcomes: 5 fixed, 34 kept correct, 3 regressed, 8 wrong in both |
| 21:04 | `kaggle kernels output` → copied artifacts (training logs, base/GRPO results, comparison report, samples, reasoning evolution, reward plot, `lora_adapter/` 240 MB) into `artifacts/` and `training/evaluation/`; raw kernel log + progress.jsonl + small results zip kept in `training/kaggle/run_v4/`. All six artifacts validate through `backend/app/services/artifact_service.py` |
| 21:08 | `python training/generate_report.py` → `docs/GRPO_TRAINING_REPORT.md` + `docs/assets/reward_progression.png`, `reward_components.png` |

**Final status: DONE — Kaggle v4 is the run of record.**
