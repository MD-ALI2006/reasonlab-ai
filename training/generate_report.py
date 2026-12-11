"""Generate the Task 05 Markdown report from real GRPO run artifacts (Kaggle/Colab T4 notebook).

Usage (from ReasonLab-AI/):
    python training/generate_report.py

Reads artifacts/*.json written by the Colab notebook and writes:
    docs/GRPO_TRAINING_REPORT.md
    docs/assets/reward_progression.png
    docs/assets/reward_components.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"

COMPONENTS = [
    ("correctness_reward_func", "A. Correctness", "#047857"),
    ("format_reward_func", "B. Format", "#0ea5e9"),
    ("reasoning_structure_reward_func", "C. Reasoning structure", "#f59e0b"),
    ("numeric_answer_reward_func", "D. Numeric answer", "#a855f7"),
]


def _load(name: str):
    return json.loads((ART / name).read_text(encoding="utf-8"))


def _smooth(xs, k=10):
    out = []
    for i in range(len(xs)):
        w = [x for x in xs[max(0, i - k + 1): i + 1] if x is not None]
        out.append(sum(w) / len(w) if w else None)
    return out


def _window_mean(xs, lo, hi):
    w = [x for x in xs[lo:hi] if x is not None]
    return sum(w) / len(w) if w else float("nan")


def _block(text: str, limit: int = 1400) -> str:
    text = (text or "").strip()
    if len(text) > limit:
        text = text[:limit] + "\n… (truncated)"
    return "```text\n" + text.replace("```", "'''") + "\n```"


def main() -> None:
    logs = _load("training_logs.json")
    report = _load("comparison_report.json")
    samples = _load("sample_comparisons.json")
    base = _load("base_model_results.json")
    grpo = _load("grpo_model_results.json")
    evo_path = ART / "reasoning_evolution.json"
    evo = json.loads(evo_path.read_text(encoding="utf-8")) if evo_path.exists() else []

    steps = logs["steps"]
    xs = [s["step"] for s in steps]
    total = [s["reward_mean"] for s in steps]
    comps = {k: [s["reward_components"].get(k) for s in steps] for k, _, _ in COMPONENTS}
    lengths = [s["completion_length"] for s in steps]

    ASSETS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(xs, total, color="#a7f3d0", linewidth=1, label="Mean total reward (per step)")
    ax.plot(xs, _smooth(total), color="#059669", linewidth=2.5, label="10-step moving average")
    ax.axhline(4.5, color="grey", linestyle=":", linewidth=1, label="Max possible (4.5)")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("Reward")
    ax.set_title("GRPO reward progression – Qwen2.5-3B-Instruct on GSM8K (Kaggle free T4)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ASSETS / "reward_progression.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    for k, label, color in COMPONENTS:
        ax.plot(xs, _smooth(comps[k]), label=label, color=color, linewidth=2)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("Reward (10-step moving average)")
    ax.set_title("Per-reward-function progression")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(ASSETS / "reward_components.png", dpi=150)
    plt.close(fig)

    n = len(steps)
    q = max(1, n // 10)
    first_total, last_total = _window_mean(total, 0, q), _window_mean(total, n - q, n)
    m = logs["manifest"]
    hp = m["grpo_config"]

    lines: list[str] = []
    add = lines.append
    add("# Task 05 – Reasoning RL with GRPO via Unsloth (free Tesla T4)\n")
    add("**SkillCraft Technology AI Engineering Internship · ReasonLab AI**\n")
    add(
        f"This report is generated from the **real** artifacts of a free-tier Tesla T4 run on **Kaggle** "
        f"(kernel `mohammedalifarooq/reasonlab-grpo-qwen25-3b-t4` version 4, `run_id: {m['run_id']}`, "
        f"finished {m['created_at'][:19]} UTC). The identical notebook was also run on Google Colab in parallel, "
        "but Colab's free tier reclaimed that runtime at step 153 of 250, so the Kaggle run is the run of record. "
        "Every number and sample below comes from `artifacts/*.json` – nothing is simulated.\n"
    )
    add("## 1. Setup\n")
    add("| Item | Value |\n|---|---|")
    add(f"| Base model | `{m['base_model']}` (4-bit, Unsloth) |")
    add(f"| Method | GRPO (TRL `GRPOTrainer` + Unsloth `PatchFastRL`, vLLM rollouts) |")
    add(f"| LoRA | r={m['lora_config']['r']}, alpha={m['lora_config']['lora_alpha']}, all attention + MLP projections |")
    add(f"| Dataset | `{m['dataset_name']}` ({m['dataset_config']}) – {m['dataset_stats']['final_train_count']} train prompts, {m['dataset_stats']['final_eval_count']} held-out test prompts |")
    add(f"| GPU | {m['gpu_name']} ({m['gpu_vram_gb']} GB) |")
    add(f"| Steps | {m['total_steps']} (generations per prompt = {hp['num_generations']}, grad. accum. = {hp['gradient_accumulation_steps']}) |")
    add(f"| Learning rate | {hp['learning_rate']} ({hp['lr_scheduler_type']}, warmup {hp['warmup_ratio']}) |")
    add(f"| Max completion length | {hp['max_completion_length']} tokens |")
    add(f"| Training time | {m['training_duration_seconds'] / 60:.1f} min |")
    fv = m["framework_versions"]
    add(f"| Frameworks | torch {fv['torch']}, transformers {fv['transformers']}, trl {fv['trl']} |\n")

    add("## 2. Rule-based reward functions\n")
    add("All rewards are deterministic Python rules (`training/src/rewards.py`, no `eval()`, no learned reward model). "
        "GRPO samples a group of completions per prompt and pushes the policy toward completions that score above the group mean.\n")
    add("| Reward | Range | What it checks |\n|---|---|---|")
    add("| A. Correctness | −1.0 … +2.0 | `<answer>` equals the GSM8K ground truth (canonical `Decimal` match) |")
    add("| B. Format | −0.5 … +1.0 | strict `<think>\\n…\\n</think>\\n\\n<answer>\\n…\\n</answer>` layout |")
    add("| C. Reasoning structure | −0.5 … +1.0 | equations, step markers, distinct numbers, lexical diversity; penalises filler & rambling |")
    add("| D. Numeric answer | −0.5 … +0.5 | `<answer>` is a clean number |")
    add("| **Total** | **−2.5 … +4.5** | sum of A–D |\n")

    add("## 3. Reward progression curve\n")
    add("![GRPO reward progression](assets/reward_progression.png)\n")
    add("![Per-reward progression](assets/reward_components.png)\n")
    add("| Window | Mean total reward | Correctness | Format | Reasoning | Numeric | Completion length (tokens) |")
    add("|---|---|---|---|---|---|---|")
    for label, lo, hi in [(f"First {q} steps", 0, q), (f"Middle {q} steps", n // 2 - q // 2, n // 2 - q // 2 + q), (f"Last {q} steps", n - q, n)]:
        add(
            f"| {label} | {_window_mean(total, lo, hi):.3f} | "
            + " | ".join(f"{_window_mean(comps[k], lo, hi):.3f}" for k, _, _ in COMPONENTS)
            + f" | {_window_mean(lengths, lo, hi):.1f} |"
        )
    add("")
    add(f"Mean total training reward moved from **{first_total:.3f}** (first {q} steps) to **{last_total:.3f}** "
        f"(last {q} steps), a change of **{last_total - first_total:+.3f}** on a −2.5…4.5 scale.\n")

    add("## 4. Before vs. after evaluation (held-out GSM8K test, greedy decoding)\n")
    add("| Metric | Before GRPO | After GRPO | Δ |\n|---|---|---|---|")
    for key, label, pct in [
        ("accuracy", "Exact-match accuracy", True),
        ("strict_format_compliance", "Strict format compliance", True),
        ("soft_format_compliance", "Soft format compliance", True),
        ("numeric_answer_rate", "Clean numeric answer rate", True),
        ("avg_total_reward", "Mean total reward", False),
        ("avg_reasoning_chars", "Mean `<think>` length (chars)", False),
        ("avg_response_length_chars", "Mean response length (chars)", False),
    ]:
        b, g = base[key], grpo[key]
        if pct:
            add(f"| {label} | {b * 100:.1f}% | {g * 100:.1f}% | {(g - b) * 100:+.1f} pp |")
        else:
            add(f"| {label} | {b:.2f} | {g:.2f} | {g - b:+.2f} |")
    add("")
    add(f"**Verdict:** `{report['outcome_verdict']}` – {report['honest_explanation']}\n")
    oc = samples["outcome_counts"]
    add(f"Per-question outcomes on {report['total_questions']} test problems: "
        f"{oc['improved']} fixed by GRPO, {oc['preserved_correct']} correct before and after, "
        f"{oc['regressed']} regressed, {oc['both_incorrect']} wrong in both.\n")

    add("## 5. Sample before-and-after reasoning outputs\n")
    by_id = {s["sample_id"]: s for s in samples["samples"]}
    chosen = []
    for cat in ("improved", "preserved_correct", "regressed", "both_incorrect"):
        chosen += [s for s in samples["samples"] if s["outcome_category"] == cat][:1]
    if len(chosen) < 3:
        chosen += [s for s in samples["samples"] if s not in chosen][: 3 - len(chosen)]
    for s in chosen:
        add(f"### Test question #{s['sample_id']} – outcome: `{s['outcome_category']}`\n")
        add(f"> {s['question']}\n")
        add(f"Ground truth: **{s['ground_truth']}**\n")
        add(f"**Before GRPO** – answer `{s['base_final_answer'] or '∅'}`, correct: {s['base_correct']}, total reward {s['base_rewards']['total_reward']:.2f}\n")
        add(_block(s["base_response"]) + "\n")
        add(f"**After GRPO** – answer `{s['grpo_final_answer'] or '∅'}`, correct: {s['grpo_correct']}, total reward {s['grpo_rewards']['total_reward']:.2f}\n")
        add(_block(s["grpo_response"]) + "\n")
    _ = by_id

    if evo:
        add("## 6. How the `<think>` reasoning developed during training\n")
        add("During training a sampled rollout was logged every few reward calls (`artifacts/reasoning_evolution.json`). "
            "This shows what the policy itself was generating as GRPO updated it.\n")
        k = max(1, len(evo) // 5)
        buckets = [evo[i: i + k] for i in range(0, len(evo), k)]
        add("| Training phase (steps) | Logged rollouts | Has `<think>…</think>` | Mean `<think>` chars | Strict format | Correct |")
        add("|---|---|---|---|---|---|")
        for bkt in buckets:
            if not bkt:
                continue
            nb = len(bkt)
            add(
                f"| {bkt[0]['global_step']}–{bkt[-1]['global_step']} | {nb} | "
                f"{sum(e['has_think'] for e in bkt) / nb * 100:.0f}% | "
                f"{sum(e['think_chars'] for e in bkt) / nb:.0f} | "
                f"{sum(e['rewards']['format_reward_func'] >= 1.0 for e in bkt) / nb * 100:.0f}% | "
                f"{sum(e['rewards']['correctness_reward_func'] >= 2.0 for e in bkt) / nb * 100:.0f}% |"
            )
        add("")
        for title, e in [("Early rollout", evo[0]), ("Late rollout", evo[-1])]:
            add(f"**{title}** (step {e['global_step']}, rewards {e['rewards']}):\n")
            add(_block(e["completion"], 1000) + "\n")

    add("## 7. Observations\n")
    add("- The `<think>` block is an explicitly generated, user-visible explanation that the format reward asks for; "
        "it is not access to the model's private internal computation.\n"
        "- All metrics above are computed by the same deterministic reward code used during training, on held-out test questions "
        "that were de-duplicated against the training split.\n"
        "- Results are from a single seed (3407) and a 50-question evaluation subset, so small accuracy differences are within noise.\n")
    add("## 8. Reproduce\n")
    add("1. **Kaggle (used for this run):** `python training/kaggle/build_kaggle_notebook.py <kaggle-user>`, then "
        "`kaggle kernels push -p <folder> --accelerator NvidiaTeslaT4`; fetch results with `kaggle kernels output <user>/reasonlab-grpo-qwen25-3b-t4`. "
        "**Colab alternative:** open `training/notebooks/ReasonLab_GRPO_Colab_T4_v2.ipynb` → Runtime → T4 GPU → Run all.\n"
        "2. Unzip `reasonlab_artifacts.zip` into `artifacts/`.\n"
        "3. Run `python training/generate_report.py` to regenerate this report.\n")

    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "GRPO_TRAINING_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote", DOCS / "GRPO_TRAINING_REPORT.md")


if __name__ == "__main__":
    main()
