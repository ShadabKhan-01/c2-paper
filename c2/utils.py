"""Config, hashing and crash-safe file helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

import yaml

SETS = ("stress", "standard")
MODES = ("D0", "D1", "D2", "D3", "D4", "D5")
MODE_NAMES = {
    "D0": "D0 Free generation", "D1": "D1 Deletion", "D2": "D2 Rule repair",
    "D3": "D3 Re-ask", "D4": "D4 Constrained, greedy", "D5": "D5 Constrained, beam",
}


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash of a text file, independent of CRLF/LF checkout."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_text(path: str | Path, text: str) -> None:
    """Atomic write (temp file, then rename)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, p)


def write_json(path: str | Path, obj: Any) -> None:
    write_text(path, json.dumps(obj, indent=2, ensure_ascii=False))


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_jsonl(path: str | Path) -> list[dict]:
    """Read JSONL. A broken last line (disconnect while writing) is ignored."""
    p = Path(path)
    if not p.exists():
        return []
    raw = p.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in raw.split("\n") if ln.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise ValueError(f"{p}: line {i + 1} is not valid JSON") from None
    return rows


def repair_tail(path: str | Path) -> None:
    """Drop a half-written last line so new records start on their own line."""
    p = Path(path)
    if p.exists():
        raw = p.read_bytes()
        if raw and not raw.endswith(b"\n"):
            write_jsonl(p, read_jsonl(p))


def append_jsonl(path: str | Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
