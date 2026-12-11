# Colab GRPO Run Log (Task 05)

Notebook: `training/notebooks/ReasonLab_GRPO_Colab_T4_Run.ipynb` (uploaded to Colab, saved in Google Drive)
Runtime: Google Colab free **Tesla T4** (15 GB), Python 3.13
Times are local (IST). Colab server logs use UTC (IST − 5:30).

| Time (IST) | Event |
|---|---|
| 14:30 | Notebook uploaded to Colab; runtime type T4; **Run all** started |
| 14:31 | GPU check: `Tesla T4 detected: True` |
| 14:31–14:33 | Installed vllm 0.11.2, transformers 4.57.6, trl 0.22.2, unsloth 2026.12.5, torch 2.9.0, bitsandbytes 0.50.2 |
| 14:33 | Embedded `training/src` + YAML config unpacked to `/content/ReasonLab-AI` |
| 14:34–14:40 | Loaded `unsloth/Qwen2.5-3B-Instruct` (4-bit) in vLLM; kernel compile + CUDA graph capture; LoRA r=64 attached (119.7M trainable params, 6.24%) |
| 14:40 | GSM8K prepared (7,473 train / 50 eval); reward sanity tests **passed** (perfect sample = 4.5) |
| 14:40–14:48 | BEFORE-GRPO baseline evaluation on 50 held-out test questions (~6 s/question) |
| 14:48 | **GRPO training started**: 250 steps, ~46 s/step, ETA ≈ 3 h 10 min |
| 14:50 | Steps 1–2: mean reward 2.40 / 2.38 (max 4.5); 25% of completions hit the 512-token limit |
| 14:55 | Added export cell (prints the results zip as base64 so it can be copied back to the project) |
| 15:13 | Step 38: mean reward now ~3.4–4.0 per step (up from ~2.4) — model adopting `<think>/<answer>` format |
| 15:13 | Colab UI showed "Connecting / Resuming execution" (browser↔runtime connection blip) — investigating |
| 15:17 | Reloaded the notebook page. Training cell (8) still **running**, cells 9–15 still queued → the server-side run survived |
| 15:18 | Runtime → Manage sessions: GPU session active, "last execution 0 minutes ago" → training is still running on the VM |
| 15:20 | Opened Colab Terminal for direct VM checks; page rendering pauses whenever the Claude window is hidden, so monitoring resumes when visible |

## Run 2 – parallel with Kaggle (2026-12-09)

| Time | Event |
|---|---|
| 15:50 | User asked to run Colab and Kaggle in parallel. Built `training/notebooks/ReasonLab_GRPO_Colab_T4_v2.ipynb` from the Kaggle notebook (same packaging fix, plain-text `[GRPO] step` progress lines, `/content` paths, final cell prints small results zip as base64 so it can be pulled without Drive) and uploaded it in a second browser tab |
| 15:51–15:55 | First Run all hung on "Allocating runtime" (Colab returned a 503); old session list was empty. Reloaded the tab and pressed Connect → T4 assigned |
| 15:55 | Run all started on T4; GPU check and install running |
| 15:58 | Install done (`packaging 26.4` reloaded cleanly) |
| 16:01 | Unsloth 2026.12.5 on Tesla T4 (14.56 GB), vLLM 0.11.2 engine initialised and model weights loaded (2.45 GiB) — **past the point where Kaggle v2 crashed**, packaging fix confirmed |
| 16:08 | Model + LoRA ready (~10 min load), dataset built, reward sanity tests passed; **baseline (before-GRPO) eval** on 50 held-out GSM8K questions running |
| 16:14 | **Baseline (before GRPO)**: accuracy **0.74**, strict format **0.62**, soft format 0.82, avg total reward **2.856**, avg length 934 chars |
| 16:15 | **GRPO training started**: 250 steps, 7,473 examples, batch 1×GA4 (4 generations), 119.7M trainable LoRA params (6.24%) |
| 16:17 | step 1 reward 2.400 · step 2 reward 2.375 — ~65 s/step early, ETA ~4.5 h |
| 16:21 | step 7/250, reward 2.46, ~40 s/step now, ETA ~3.2 h (≈19:30). Kaggle v4 still queued (backup) |
| 16:32 | step 26/250 · mean reward first 10 steps **2.27** → last 10 **2.86** · elapsed 18 min, ETA ~2.6 h. Kaggle v4 still queued |
| 16:41 | step 39/250 · last-10 mean reward **3.21** (start 2.27) · ETA ~2.4 h |
| 16:50 | step 51/250 (20%) · last-10 mean reward **3.42** (max possible 4.5), best steps 4.0–4.2 · ETA ~2.3 h. Kaggle v4 still queued |
| 17:02 | step 71/250 · last-10 mean **3.42** (dip to 2.91 at step 65 — single-prompt steps are noisy) · ETA ~2 h |
| 17:10 | step 86/250 · last-10 mean **3.78**; step 75 hit the max 4.5 on all 4 generations · ETA ~1.8 h |
| 17:18 | **step 100/250 (40%)** · 25-step window means: 1–25 **2.60** → 26–50 **3.24** → 51–75 **3.34** → 76–100 **3.56** · ETA ~1.6 h (≈18:55). Kaggle v4 still queued (~90 min) |
| 17:20 | Browser↔runtime link dropped briefly ("Connecting" / "Resuming execution"); runtime kept training and output caught up — step 108, last-10 mean **3.97** |
| 17:27 | Last step received: **114/250**, last-10 mean reward **3.95** (elapsed 72 min) |
| 17:27–18:05 | Monitoring stalled (laptop most likely idle-slept); when it resumed the notebook showed **Reconnect T4** and *Manage sessions* listed **no active sessions** → the Colab runtime was reclaimed and the in-memory run (no outputs written yet) was lost |
| 18:06 | Fix: enabled keep-awake for the laptop for the rest of the session; reconnected (fresh T4 granted) and pressed **Run all** again (run 3) |
| 18:24 | Run 3: install + model load done (~15 min); baseline eval running |
| 18:29 | Run 3: baseline identical to run 2 (acc 0.74, strict 0.62, reward 2.856 — deterministic); **GRPO training started**, ETA ≈21:00 |
| 18:46 | Run 3 step 26/250 · first-10 mean 2.07 → last-10 **2.84** · ETA ~2.6 h. Kaggle v4: KernelWorkerStatus.RUNNING |
| 19:00 | Colab run 3 step 46/250 · last-10 mean **3.05** · ETA ~2.4 h. (Kaggle v4 at step 20 in parallel) |
| 19:16 | Colab run 3 step 72/250 · last-10 mean **3.33** · ETA ~2 h |
| 19:32 | Colab run 3 **step 103/250** (past the point where run 2 died) · 25-step window means 2.42 → 3.07 → 3.25 → 3.43 · ETA ~1.5 h |
| 19:46 | Colab run 3 step 132/250 (53%) · last-10 mean **3.65** · completions shortening to ~100–280 tokens · ETA ~70 min |
| 19:56 | **Run 3 runtime terminated by Colab at step 153/250** (last-10 mean ~3.2–4.1 in the final stretch; 25-step windows 2.42 → 3.07 → 3.25 → 3.43 → ~3.7). Laptop was awake this time and *Manage sessions* again shows **no active sessions** → free-tier GPU usage limit (≈5 h of T4 today across 3 runs). Not restarting Colab; **Kaggle v4 (step 137, healthy) is the run of record** |
