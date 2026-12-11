"""Poll a Kaggle kernel run and print one line per notable event (for live monitoring).

Prints: status changes, key setup milestones, every Nth `[GRPO] step` line, and any error lines.
Also appends raw progress lines to training/kaggle/live_progress.log.

Usage: python training/kaggle/watch_kaggle.py <owner/slug> [poll_seconds] [every_n_steps]
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

KAGGLE = r"C:\Users\Farooq\AppData\Local\Programs\Python\Python311\Scripts\kaggle.exe"
LOG = Path(__file__).resolve().parent / "live_progress.log"

MILESTONES = [
    "Tesla T4 detected", "INSTALL DONE", "vllm ", "Loaded unsloth", "final_train_count",
    "Reward sanity tests passed", "accuracy ", "strict_format_compliance", "[GRPO] training start",
    "GRPO training finished", "Verdict:", "Outcome counts", "Full bundle:", "logged training completions",
]
ERR = re.compile(r"(Traceback|Error:|ERROR(?! \d\d-\d\d .*fa_utils)|CUDA out of memory|Killed|OutOfMemory|exception)", re.I)


def run(args):
    try:
        return subprocess.run([KAGGLE, *args], capture_output=True, text=True, timeout=120).stdout
    except Exception as exc:  # transient CLI/network failure
        return f"__cli_error__ {exc}"


def main() -> None:
    ref = sys.argv[1]
    poll = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    seen = 0
    last_status = None
    while True:
        st = run(["kernels", "status", ref]).strip()
        m = re.search(r'status "([^"]+)"', st)
        status = m.group(1) if m else st[:120]
        if status != last_status:
            print(f"{time.strftime('%H:%M:%S')} STATUS {status}", flush=True)
            last_status = status
        raw = run(["kernels", "logs", ref])
        try:
            events = json.loads(raw) if raw.strip().startswith("[") else []
        except json.JSONDecodeError:
            events = []
        new = events[seen:]
        seen = max(seen, len(events))
        for e in new:
            for line in str(e.get("data", "")).splitlines():
                s = line.strip()
                if not s:
                    continue
                if s.startswith("[GRPO] step"):
                    with LOG.open("a", encoding="utf-8") as fh:
                        fh.write(s + "\n")
                    step = int(re.search(r"step (\d+)/", s).group(1))
                    if step == 1 or step % every == 0:
                        print(time.strftime("%H:%M:%S"), s[:260], flush=True)
                elif ERR.search(s) and "SyntaxWarning" not in s and "FutureWarning" not in s:
                    print(time.strftime("%H:%M:%S"), "ERR", s[:260], flush=True)
                elif any(k in s for k in MILESTONES):
                    print(time.strftime("%H:%M:%S"), "INFO", s[:220], flush=True)
        if any(k in status for k in ("COMPLETE", "ERROR", "CANCEL")):
            print(f"{time.strftime('%H:%M:%S')} FINAL {status}", flush=True)
            return
        time.sleep(poll)


if __name__ == "__main__":
    main()
