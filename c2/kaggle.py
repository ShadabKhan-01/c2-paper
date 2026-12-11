"""Run one CLI command per model, each on its own GPU (Kaggle "GPU T4 x2").

Each GPU runs one model at a time and takes the next one when it is free. Each process writes its own log file in RUN/logs; the notebook shows progress.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable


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
            every: int = 120, deadline: float | None = None,
            on_done: Callable[[str], None] | None = None) -> None:
    """``python -m c2.cli <command> --model <m> --out <run> <extra>`` for every model.

    Each GPU runs one model at a time and takes the next model in ``models`` when it is
    free, so three models on two GPUs need no more than two at once. With ``deadline`` (a
    time.time() value) each process gets ``--max-minutes`` up to the deadline, and a model
    not yet started when the deadline has passed is not started. ``on_done(model)`` is called
    when a model's process ends (the notebook rebuilds the tables there, so the statistics of
    every finished model are saved even if the session is cut off later).

    Raises RuntimeError if any process fails, after printing the end of its log.
    """
    n_gpu = gpu_count()
    if n_gpu == 0 and command != "tree":
        raise RuntimeError("No GPU. Kaggle: Settings > Accelerator > GPU T4 x2.")
    logs = Path(run) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    queue = list(models)
    running: dict[int, tuple[str, Path, subprocess.Popen]] = {}
    failed: list[str] = []

    def start(gpu: int, model: str) -> None:
        log = logs / f"{model}_{command}.log"
        env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               **os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        cmd = [sys.executable, "-m", "c2.cli", command, "--model", model, "--out", run,
               *extra.split()]
        if deadline:
            cmd += ["--max-minutes", f"{(deadline - time.time()) / 60:.1f}"]
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        running[gpu] = (model, log, subprocess.Popen(
            cmd, env=env, stdout=open(log, "a", encoding="utf-8"), stderr=subprocess.STDOUT))
        print(f"Started {command} for {model} on GPU {gpu}; log {log}", flush=True)

    while queue or running:
        for gpu in range(max(1, n_gpu)):
            if gpu not in running and queue:
                model = queue.pop(0)
                if deadline and time.time() > deadline:
                    print(f"Time limit reached: {model} not started. Commit again to continue.")
                    continue
                start(gpu, model)
        if not running:
            break
        time.sleep(every)
        for gpu, (model, log, p) in list(running.items()):
            if p.poll() is None:
                print(f"[{time.strftime('%H:%M')}] {model}: {_tail(log, 1)}", flush=True)
                continue
            print(f"\n----- {model} {command} (exit {p.returncode}) -----\n{_tail(log, 25)}",
                  flush=True)
            if p.returncode:
                failed.append(model)
            del running[gpu]
            if on_done:
                on_done(model)
    if failed:
        raise RuntimeError(f"{command} failed for {failed}; see the log above.")
