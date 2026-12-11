"""Build the Kaggle (GPU T4) version of the ReasonLab GRPO notebook.

Starts from training/notebooks/ReasonLab_GRPO_Colab_T4_Run.ipynb (which embeds training/src
and the YAML config) and adapts it for a Kaggle batch run:
  * single T4 (CUDA_VISIBLE_DEVICES=0), Kaggle paths (/kaggle/working)
  * pip/uv install for the Kaggle image
  * plain-text per-step progress lines + progress.jsonl (readable via `kaggle kernels logs`)
  * no Colab-only cells (files.download)

Usage: python training/kaggle/build_kaggle_notebook.py <kaggle-username>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_NB = ROOT / "training" / "notebooks" / "ReasonLab_GRPO_Colab_T4_Run.ipynb"
OUT_DIR = ROOT / "training" / "kaggle"
NB_NAME = "ReasonLab_GRPO_Kaggle_T4.ipynb"
TITLE = "ReasonLab GRPO Qwen25 3B T4"
SLUG = "reasonlab-grpo-qwen25-3b-t4"

INSTALL = r'''
import os, subprocess, sys
try:
    import numpy, PIL
    _numpy = f"numpy=={numpy.__version__}"
    _pil = f"pillow=={PIL.__version__}"
except Exception:
    _numpy, _pil = "numpy", "pillow"
with open("/tmp/unsloth_vllm_overrides.txt", "w") as f:
    f.write("numba>=0.61.2\n")
print("Python", sys.version)
!pip install -q uv
!uv pip install --system -q --upgrade --override /tmp/unsloth_vllm_overrides.txt vllm==0.11.2 {_numpy} {_pil} torchvision bitsandbytes xformers unsloth pyyaml
!uv pip install --system -q triton
!uv pip install --system -q transformers==4.57.6
!uv pip install --system -q --no-deps trl==0.22.2
# The install upgrades `packaging` on disk while the kernel already imported the old copy;
# drop the cached modules so every later import sees one consistent version.
import importlib
for _m in [m for m in list(sys.modules) if m == "packaging" or m.startswith("packaging.")]:
    del sys.modules[_m]
importlib.invalidate_caches()
import packaging, packaging.version, packaging.specifiers
print("packaging", packaging.__version__)
print("INSTALL DONE", flush=True)
'''

PROGRESS_CB = r'''
# Plain-text progress line per GRPO step (visible in `kaggle kernels logs`) + progress.jsonl
from transformers import TrainerCallback
PROGRESS_FILE = Path("/kaggle/working/progress.jsonl")
class ProgressPrinter(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or "reward" not in logs:
            return
        el = time.time() - train_start
        s = int(state.global_step); mx = int(state.max_steps or 1)
        eta = el / max(s, 1) * (mx - s)
        rc = {k.split("/")[1][:4]: round(float(v), 3) for k, v in logs.items()
              if k.startswith("rewards/") and k.endswith("/mean")}
        clen = logs.get("completions/mean_length", logs.get("completion_length"))
        print(f"[GRPO] step {s}/{mx} reward={logs['reward']:.3f} std={logs.get('reward_std', 0):.3f} "
              f"loss={logs.get('loss', float('nan')):.4f} len={clen} comps={rc} "
              f"elapsed={el/60:.1f}m eta={eta/60:.1f}m", flush=True)
        with PROGRESS_FILE.open("a") as fh:
            fh.write(json.dumps({"step": s, "max_steps": mx, "reward": logs["reward"], "components": rc,
                                 "loss": logs.get("loss"), "completion_length": clen,
                                 "elapsed_min": round(el / 60, 2)}) + "\n")
'''


def src(cell):
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def set_src(cell, text):
    text = text.strip("\n")
    lines = text.split("\n")
    cell["source"] = [l + "\n" for l in lines[:-1]] + [lines[-1]]


def main(username: str) -> None:
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    cells = []
    for c in nb["cells"]:
        s = src(c)
        if c["cell_type"] == "code" and "files.download" in s:
            continue  # Colab-only
        if c["cell_type"] == "code" and "B64START" in s:
            continue
        if c["cell_type"] == "markdown" and s.startswith("# ReasonLab AI"):
            s = s.replace("(Colab T4 training run)", "(Kaggle GPU T4 training run)")
            s = s.replace("Runtime: **Runtime → Change runtime type → T4 GPU**, then **Run all**.",
                          "Runs as a Kaggle batch notebook on a single NVIDIA T4 (pushed with `kaggle kernels push`).")
        if c["cell_type"] == "code" and 'os.environ["UNSLOTH_VLLM_STANDBY"]' in s and "nvidia-smi" in s:
            s = 'import os\nos.environ["CUDA_VISIBLE_DEVICES"] = "0"   # Kaggle T4 x2 -> use one GPU\n' + s
        if c["cell_type"] == "code" and "unsloth_vllm_overrides" in s:
            s = INSTALL
        s = s.replace('Path("/content/ReasonLab-AI")', 'Path("/kaggle/working/ReasonLab-AI")')
        s = s.replace('Path("/content/grpo_outputs")', 'Path("/kaggle/tmp/grpo_outputs")')
        s = s.replace('Path("/content/reasonlab_artifacts.zip")', 'Path("/kaggle/working/reasonlab_artifacts.zip")')
        s = s.replace('Path("/content/reasonlab_results_small.zip")', 'Path("/kaggle/working/reasonlab_results_small.zip")')
        if c["cell_type"] == "code" and "trainer.train()" in s:
            s = PROGRESS_CB + "\n" + s
            s = s.replace('report_to="none", output_dir=str(output_dir),',
                          'report_to="none", output_dir=str(output_dir), disable_tqdm=True,')
            s = s.replace("callbacks=[telemetry_cb],", "callbacks=[telemetry_cb, ProgressPrinter()],")
            s = s.replace("trainer.train()", 'print("[GRPO] training start", flush=True)\ntrainer.train()')
        if c["cell_type"] == "markdown" and "Export artifacts" in s:
            s = s.replace("+ ZIP", "+ ZIP (saved to /kaggle/working → Kaggle output)")
        set_src(c, s)
        c.pop("execution_count", None) if c["cell_type"] == "markdown" else None
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
        cells.append(c)

    must = ["disable_tqdm=True", "ProgressPrinter()", "/kaggle/working/ReasonLab-AI", "CUDA_VISIBLE_DEVICES", "uv pip install --system"]
    joined = "\n".join(src(c) for c in cells)
    missing = [m for m in must if m not in joined]
    if missing:
        raise SystemExit(f"Transformation failed, missing: {missing}")

    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}}
    nb["nbformat"], nb["nbformat_minor"] = 4, 4
    (OUT_DIR / NB_NAME).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {
        "id": f"{username}/{SLUG}",
        "title": TITLE,
        "code_file": NB_NAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Built", OUT_DIR / NB_NAME, "and kernel-metadata.json for", meta["id"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "USERNAME")
