"""End-to-end GRPO training script using Unsloth, vLLM, and TRL GRPOTrainer.

Designed for Google Colab Tesla T4 GPU (15 GB VRAM). Configurable via
training/configs/grpo_qwen25_3b_t4.yaml with smoke_test and full profiles.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from training.src.config_loader import load_training_config
from training.src.dataset import prepare_gsm8k_datasets
from training.src.evaluate import (
    run_model_evaluation,
    save_phase3_evaluation_bundle,
    verify_lora_adapter_exists,
)
from training.src.rewards import (
    build_weighted_reward_funcs,
    correctness_reward_func,
    format_reward_func,
    numeric_answer_reward_func,
    reasoning_structure_reward_func,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _extract_reward_components(logs: dict[str, Any]) -> dict[str, float]:
    components: dict[str, float] = {}
    for key, value in logs.items():
        if key.startswith("rewards/") and isinstance(value, (int, float)):
            clean_name = key.replace("rewards/", "").replace("/mean", "")
            components[clean_name] = round(float(value), 5)
    return components


def build_grpo_telemetry_callback(start_time: float):
    """Create a TrainerCallback that records step-level rewards, LR, loss, and GPU memory."""
    import torch
    from transformers import TrainerCallback

    class GRPOTelemetryCallback(TrainerCallback):
        def __init__(self) -> None:
            self.records: list[dict[str, Any]] = []

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or ("loss" not in logs and "reward" not in logs):
                return
            mem_alloc_mb = (
                round(torch.cuda.memory_allocated(0) / (1024**2), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            mem_peak_mb = (
                round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            reward_components = _extract_reward_components(logs)
            # Newer TRL versions log "completions/mean_length" instead of "completion_length"
            comp_len = logs.get("completion_length", logs.get("completions/mean_length"))
            self.records.append(
                {
                    "step": int(state.global_step),
                    "epoch": round(float(logs["epoch"]), 4) if "epoch" in logs else None,
                    "loss": round(float(logs["loss"]), 5) if "loss" in logs else None,
                    "reward_mean": round(float(logs["reward"]), 5) if "reward" in logs else None,
                    "reward_std": round(float(logs["reward_std"]), 5) if "reward_std" in logs else None,
                    "kl": round(float(logs["kl"]), 5) if "kl" in logs else None,
                    "completion_length": round(float(comp_len), 2)
                    if isinstance(comp_len, (int, float))
                    else None,
                    "learning_rate": float(logs["learning_rate"]) if "learning_rate" in logs else None,
                    "grad_norm": round(float(logs["grad_norm"]), 5) if "grad_norm" in logs else None,
                    "gpu_memory_allocated_mb": mem_alloc_mb,
                    "gpu_memory_peak_mb": mem_peak_mb,
                    "elapsed_seconds": round(time.time() - start_time, 2),
                    "reward_components": reward_components,
                }
            )

    return GRPOTelemetryCallback()


def save_training_logs_csv(records: list[dict[str, Any]], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "step",
        "epoch",
        "loss",
        "reward_mean",
        "reward_std",
        "correctness_reward",
        "format_reward",
        "reasoning_structure_reward",
        "numeric_answer_reward",
        "learning_rate",
        "kl",
        "completion_length",
        "grad_norm",
        "gpu_memory_allocated_mb",
        "gpu_memory_peak_mb",
        "elapsed_seconds",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            comps = row.get("reward_components", {})
            writer.writerow(
                {
                    "step": row.get("step"),
                    "epoch": row.get("epoch"),
                    "loss": row.get("loss"),
                    "reward_mean": row.get("reward_mean"),
                    "reward_std": row.get("reward_std"),
                    "correctness_reward": comps.get("correctness_reward_func"),
                    "format_reward": comps.get("format_reward_func"),
                    "reasoning_structure_reward": comps.get("reasoning_structure_reward_func"),
                    "numeric_answer_reward": comps.get("numeric_answer_reward_func"),
                    "learning_rate": row.get("learning_rate"),
                    "kl": row.get("kl"),
                    "completion_length": row.get("completion_length"),
                    "grad_norm": row.get("grad_norm"),
                    "gpu_memory_allocated_mb": row.get("gpu_memory_allocated_mb"),
                    "gpu_memory_peak_mb": row.get("gpu_memory_peak_mb"),
                    "elapsed_seconds": row.get("elapsed_seconds"),
                }
            )


def run_pipeline(config_path: str | None = None, mode_override: str | None = None) -> None:
    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")

    from unsloth import FastLanguageModel, PatchFastRL, is_bfloat16_supported

    PatchFastRL("GRPO", FastLanguageModel)

    import torch
    import transformers
    import trl
    from trl import GRPOConfig, GRPOTrainer

    cfg = load_training_config(config_path=config_path, mode_override=mode_override)
    profile = cfg["active_profile"]
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    ds_cfg = cfg["dataset"]
    reward_weights = cfg.get("rewards", {}).get("weights")
    seed = int(cfg.get("seed", 3407))

    raw_artifacts = Path(cfg["paths"]["artifacts_dir"])
    artifacts_dir = raw_artifacts if raw_artifacts.is_absolute() else (REPO_ROOT / raw_artifacts)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_output = Path(cfg["paths"]["output_dir"])
    output_dir = raw_output if raw_output.is_absolute() else (REPO_ROOT / raw_output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg["model_name"],
        max_seq_length=int(model_cfg["max_seq_length"]),
        load_in_4bit=bool(model_cfg["load_in_4bit"]),
        fast_inference=bool(model_cfg["fast_inference"]),
        max_lora_rank=int(lora_cfg["r"]),
        gpu_memory_utilization=float(model_cfg["gpu_memory_utilization"]),
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=int(lora_cfg["r"]),
        target_modules=list(lora_cfg["target_modules"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0)),
        bias=str(lora_cfg.get("bias", "none")),
        use_gradient_checkpointing=lora_cfg["use_gradient_checkpointing"],
        random_state=seed,
    )

    train_ds, eval_ds, ds_stats = prepare_gsm8k_datasets(
        dataset_name=ds_cfg["name"],
        dataset_config=ds_cfg["config"],
        train_split=ds_cfg["train_split"],
        test_split=ds_cfg["test_split"],
        seed=seed,
        max_train_samples=profile.get("max_train_samples"),
        n_eval_samples=profile.get("n_eval_samples"),
        deduplicate_leakage=bool(ds_cfg.get("deduplicate_leakage", True)),
        stats_output_path=artifacts_dir / "dataset_stats.json",
    )

    base_results = run_model_evaluation(
        eval_ds,
        model_label=f"{model_cfg['model_name']} (Before GRPO)",
        model_role="base",
        model=model,
        tokenizer=tokenizer,
        lora_request=None,
        dataset_name=ds_cfg["name"],
        eval_split=ds_cfg["test_split"],
        seed=seed,
        max_tokens=int(profile["max_completion_length"]),
        reward_weights=reward_weights,
    )

    training_args = GRPOConfig(
        use_vllm=bool(profile["use_vllm"]),
        learning_rate=float(profile["learning_rate"]),
        adam_beta1=float(profile["adam_beta1"]),
        adam_beta2=float(profile["adam_beta2"]),
        weight_decay=float(profile["weight_decay"]),
        warmup_ratio=float(profile["warmup_ratio"]),
        lr_scheduler_type=str(profile["lr_scheduler_type"]),
        optim=str(profile["optim"]),
        logging_steps=int(profile["logging_steps"]),
        per_device_train_batch_size=int(profile["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(profile["gradient_accumulation_steps"]),
        num_generations=int(profile["num_generations"]),
        max_prompt_length=int(profile["max_prompt_length"]),
        max_completion_length=int(profile["max_completion_length"]),
        max_steps=int(profile["max_steps"]),
        save_steps=int(profile["save_steps"]),
        max_grad_norm=float(profile["max_grad_norm"]),
        seed=seed,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        report_to="none",
        output_dir=str(output_dir),
    )

    train_start = time.time()
    telemetry_cb = build_grpo_telemetry_callback(train_start)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=build_weighted_reward_funcs(reward_weights),
        args=training_args,
        train_dataset=train_ds,
        callbacks=[telemetry_cb],
    )

    trainer.train()
    train_duration = round(time.time() - train_start, 2)

    lora_dir = artifacts_dir / "lora_adapter"
    model.save_lora(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    verify_lora_adapter_exists(lora_dir)
    after_lora = model.load_lora(str(lora_dir))
    grpo_results = run_model_evaluation(
        eval_ds,
        model_label="Qwen2.5-3B-GRPO (After GRPO)",
        model_role="grpo",
        model=model,
        tokenizer=tokenizer,
        lora_request=after_lora,
        adapter_path=str(lora_dir),
        dataset_name=ds_cfg["name"],
        eval_split=ds_cfg["test_split"],
        seed=seed,
        max_tokens=int(profile["max_completion_length"]),
        reward_weights=reward_weights,
    )

    eval_output_dir = Path(__file__).resolve().parent.parent / "evaluation"
    save_phase3_evaluation_bundle(
        base_results=base_results,
        grpo_results=grpo_results,
        output_dirs=[artifacts_dir, eval_output_dir],
    )

    steps_out = telemetry_cb.records
    rewards_valid = [s["reward_mean"] for s in steps_out if s["reward_mean"] is not None]
    losses_valid = [s["loss"] for s in steps_out if s["loss"] is not None]
    lengths_valid = [s["completion_length"] for s in steps_out if s["completion_length"] is not None]
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    gpu_vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    logs_payload = {
        "data_source": "real_colab_training",
        "manifest": {
            "run_id": f"grpo-{cfg['run_mode']}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_name": "Qwen2.5-3B-GRPO",
            "base_model": model_cfg["model_name"],
            "dataset_name": ds_cfg["name"],
            "dataset_config": ds_cfg["config"],
            "gpu_name": gpu_name,
            "gpu_vram_gb": gpu_vram_gb,
            "framework_versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "trl": trl.__version__,
            },
            "grpo_config": profile,
            "lora_config": lora_cfg,
            "dataset_stats": ds_stats,
            "training_duration_seconds": train_duration,
            "total_steps": len(steps_out),
            "adapter_saved": True,
            "adapter_path": str(lora_dir),
        },
        "steps": steps_out,
        "summary": {
            "total_steps": len(steps_out),
            "initial_reward_mean": rewards_valid[0] if rewards_valid else None,
            "final_reward_mean": rewards_valid[-1] if rewards_valid else None,
            "peak_reward_mean": max(rewards_valid) if rewards_valid else None,
            "final_loss": losses_valid[-1] if losses_valid else None,
            "avg_completion_length": round(sum(lengths_valid) / len(lengths_valid), 2)
            if lengths_valid
            else None,
        },
    }

    (artifacts_dir / "training_logs.json").write_text(json.dumps(logs_payload, indent=2), encoding="utf-8")
    save_training_logs_csv(steps_out, artifacts_dir / "training_logs.csv")

    zip_path = artifacts_dir.parent / "reasonlab_artifacts.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in artifacts_dir.rglob("*"):
            if fp.is_file() and fp.suffix != ".db" and fp.name not in {".gitkeep", "README.md"}:
                zf.write(fp, fp.relative_to(artifacts_dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ReasonLab AI GRPO training.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--mode", type=str, choices=["smoke_test", "full"], default=None)
    args = parser.parse_args()
    run_pipeline(config_path=args.config, mode_override=args.mode)
