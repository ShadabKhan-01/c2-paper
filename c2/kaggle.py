"""Run one CLI command per model, each on its own GPU (Kaggle "GPU T4 x2").

With two GPUs the two models run at the same time; with one GPU they run one after the
other. Each process writes its own log file in RUN/logs; the notebook shows progress.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return 0
    return sum(line.startswith("GPU ") for line in out.stdout.splitlines())


def restore(run: str, inputs: str = "/kaggle/input") -> None:
    """Copy the outputs of an earlier run (a notebook output attached as input) into ``run``.

    Of several attached copies the one with the most generated records is used. Files
    already in ``run`` are kept.
    """
    name = Path(run).name
    found = [p for p in Path(inputs).glob(f"**/{name}") if (p / "raw").is_dir()]
    if not found:
        print("No earlier run attached; starting fresh.")
        return

    def records(p: Path) -> int:
        return sum(f.read_bytes().count(b"\n") for f in (p / "raw").glob("*.jsonl"))

    best = max(found, key=records)
    for src in best.rglob("*"):
        dst = Path(run) / src.relative_to(best)
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print(f"Restored {records(best)} generated records from {best}")


def _tail(path: Path, n: int) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def on_gpus(command: str, models: list[str], run: str, extra: str = "",
            every: int = 120) -> None:
    """``python -m c2.cli <command> --model <m> --out <run> <extra>`` for every model.

    Raises RuntimeError if any process fails, after printing the end of its log.
    """
    n_gpu = gpu_count()
    if n_gpu == 0 and command != "tree":
        raise RuntimeError("No GPU. Kaggle: Settings > Accelerator > GPU T4 x2.")
    logs = Path(run) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    batches = [models] if n_gpu >= len(models) else [[m] for m in models]
    for batch in batches:
        procs = []
        for gpu, model in enumerate(batch):
            log = logs / f"{model}_{command}.log"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            cmd = [sys.executable, "-m", "c2.cli", command, "--model", model, "--out", run,
                   *extra.split()]
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            procs.append((model, log, subprocess.Popen(
                cmd, env=env, stdout=open(log, "a", encoding="utf-8"), stderr=subprocess.STDOUT)))
        print(f"Started {command} for {batch} on {len(batch)} GPU(s); logs in {logs}")
        while any(p.poll() is None for _, _, p in procs):
            time.sleep(every)
            for model, log, p in procs:
                if p.poll() is None:
                    print(f"[{time.strftime('%H:%M')}] {model}: {_tail(log, 1)}", flush=True)
        failed = []
        for model, log, p in procs:
            print(f"\n----- {model} {command} (exit {p.returncode}) -----\n{_tail(log, 25)}")
            if p.returncode:
                failed.append(model)
        if failed:
            raise RuntimeError(f"{command} failed for {failed}; see the log above.")
