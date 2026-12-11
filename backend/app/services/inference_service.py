"""Honest inference availability checker, optional local LoRA runner, and Colab endpoint bridge.

Per project integrity rules:
- Model training happens in Google Colab (Tesla T4), not on the user's laptop.
- Never return hardcoded or simulated model responses.
- Clearly report when local GPU/adapter inference is unavailable, while supporting
  either a live Colab endpoint (REASONLAB_COLAB_INFERENCE_URL) or a real local
  CUDA + LoRA adapter when present.
"""

from __future__ import annotations

import asyncio
import importlib.util
import time
from pathlib import Path
from typing import Any

import requests

from backend.app.core.config import get_settings
from backend.app.services.artifact_service import LORA_ADAPTER_DIR
from backend.app.utils.grpo_rewards import (
    SYSTEM_PROMPT,
    evaluate_completion_rewards,
    extract_think_trace,
    extract_xml_answer,
)

_LOCAL_MODEL_CACHE: dict[str, Any] = {}


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _is_valid_lora_dir(lora_dir: Path) -> bool:
    return lora_dir.is_dir() and (lora_dir / "adapter_config.json").is_file()


def get_inference_status() -> dict[str, Any]:
    settings = get_settings()
    lora_dir = settings.artifacts_dir / LORA_ADAPTER_DIR
    has_lora = _is_valid_lora_dir(lora_dir)
    colab_url = settings.colab_inference_url

    cuda_available = False
    if _has_module("torch"):
        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False

    transformers_ready = _has_module("transformers") and _has_module("peft")

    if colab_url:
        return {
            "available": True,
            "mode": "colab_remote_endpoint",
            "adapter_present": has_lora,
            "cuda_available": cuda_available,
            "endpoint": colab_url,
            "message": "Connected to configured Colab inference endpoint.",
        }

    if has_lora and cuda_available and transformers_ready:
        return {
            "available": True,
            "mode": "local_cuda_adapter",
            "adapter_present": True,
            "cuda_available": True,
            "endpoint": None,
            "message": "Local CUDA GPU and trained LoRA adapter detected in artifacts/lora_adapter.",
        }

    return {
        "available": False,
        "mode": "unavailable",
        "adapter_present": has_lora,
        "cuda_available": cuda_available,
        "endpoint": None,
        "message": (
            "Live model inference is not active locally. Model training and GPU inference run on "
            "a free cloud Tesla T4 (Kaggle: training/kaggle/, Colab: training/notebooks/). "
            "Export Colab artifacts to inspect real Base/GRPO evaluation outputs, or set "
            "REASONLAB_COLAB_INFERENCE_URL to connect a live Colab endpoint."
        ),
    }


def load_local_lora_model(lora_dir: Path) -> tuple[Any, Any]:
    """Load base Qwen2.5-3B model + saved LoRA adapter and tokenizer safely."""
    if not _is_valid_lora_dir(lora_dir):
        raise FileNotFoundError(
            f"Valid LoRA adapter (with adapter_config.json) not found at '{lora_dir}'."
        )

    cache_key = str(lora_dir.resolve())
    if cache_key in _LOCAL_MODEL_CACHE:
        return _LOCAL_MODEL_CACHE[cache_key]

    import torch  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    base_model_id = "unsloth/Qwen2.5-3B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(str(lora_dir))
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir))
    peft_model.eval()
    _LOCAL_MODEL_CACHE[cache_key] = (peft_model, tokenizer)
    return peft_model, tokenizer


def run_local_adapter_generation(question: str, lora_dir: Path, max_new_tokens: int = 512) -> dict[str, Any]:
    """Format prompt, generate structured reasoning output, and extract final answer."""
    import torch  # type: ignore

    model, tokenizer = load_local_lora_model(lora_dir)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    latency = round(time.perf_counter() - t0, 4)

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][prompt_len:]
    raw_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return {
        "raw_response": raw_text,
        "explanation": extract_think_trace(raw_text) or None,
        "extracted_answer": extract_xml_answer(raw_text) or None,
        "latency_seconds": latency,
        "model_name": "Qwen2.5-3B-GRPO (Local LoRA)",
    }


async def run_live_comparison(question: str, ground_truth: str | None = None) -> dict[str, Any]:
    status = get_inference_status()
    colab_url = get_settings().colab_inference_url
    if not status["available"] or not colab_url:
        return {
            "available": False,
            "status": status["mode"],
            "message": status["message"],
            "before": None,
            "after": None,
        }

    endpoint = colab_url.rstrip("/") + "/compare"
    try:
        def _post() -> dict[str, Any]:
            resp = requests.post(
                endpoint,
                json={"system_prompt": SYSTEM_PROMPT, "question": question},
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json()

        payload = await asyncio.to_thread(_post)
    except Exception as exc:
        return {
            "available": False,
            "status": "colab_endpoint_error",
            "message": f"Failed to reach configured Colab inference endpoint ({endpoint}): {exc}",
            "before": None,
            "after": None,
        }

    before_text = str(payload.get("before_response", ""))
    after_text = str(payload.get("after_response", ""))
    gt = ground_truth or ""

    return {
        "available": True,
        "status": "live_colab_response",
        "message": "Generated live responses from connected Colab endpoint.",
        "before": {
            "response": before_text,
            "rewards": evaluate_completion_rewards(before_text, gt) if gt else None,
        },
        "after": {
            "response": after_text,
            "rewards": evaluate_completion_rewards(after_text, gt) if gt else None,
        },
    }
