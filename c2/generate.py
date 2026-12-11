"""Resumable generation of the raw outputs D0, D3, D4, D5 (paper 4.6, stage 2)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from c2.backend import model_quant
from c2.codes import Vocabulary
from c2.data import load_notes
from c2.parse import parse_codes
from c2.prompts import PROMPTS_HASH, coding_prompt, reask_prompt, select_shots, shots_hash
from c2.tree import TREE_VERSION, CodeTree
from c2.utils import append_jsonl, read_jsonl, repair_tail, sha256_text, write_json

logger = logging.getLogger(__name__)

GEN_MODES = ("D0", "D4", "D3", "D5")   # D3 needs D0; D5 (slowest) last. D1, D2 need no model.


def gen_path(out: Path, model: str, set_name: str, mode: str) -> Path:
    return Path(out) / "raw" / f"{model}_{set_name}_{mode}.jsonl"


def check_backend_dir(out: Path, backend_name: str) -> None:
    """Mock output may only live in a folder whose name contains 'mock', and only there."""
    is_mock_dir = "mock" in Path(out).name
    if (backend_name == "mock") != is_mock_dir:
        raise ValueError(f"Backend '{backend_name}' may not write to {out}")


def fingerprint(cfg: dict, model: str, mode: str, backend_name: str, vocab_hash: str,
                examples_hash: str | None = None) -> str:
    """Everything that must not change inside one output file.

    ``examples_hash`` is the hash of the few-shot examples; zero-shot runs leave it out, so
    their fingerprints are those of version 1.
    """
    d = cfg["decoding"]
    beams = d["num_beams"] if mode == "D5" else 1
    parts = (backend_name, cfg["models"][model]["hf_id"], model_quant(cfg, model),
             d["max_new_tokens"], beams, PROMPTS_HASH, vocab_hash,
             TREE_VERSION if mode in ("D4", "D5") else None)
    if examples_hash:
        parts += (examples_hash,)
    if cfg["models"][model].get("system"):
        parts += (cfg["models"][model]["system"],)
    return sha256_text(repr(parts))[:16]


def invalid_codes(record: dict, vocab: Vocabulary) -> list[str]:
    return [c for c in parse_codes(record["text"], record["hit_cap"]) if c not in vocab]


def run_mode(backend, cfg: dict, vocab: Vocabulary, vocab_hash: str, tree: CodeTree | None,
             out: Path, model: str, set_name: str, mode: str, split: str, limit: int | None,
             deadline: float | None = None) -> int:
    """Generate one mode for one set; notes already on disk are skipped.

    Stops cleanly at ``deadline`` (a time.time() value), so a Kaggle run can end and
    save its output before the session limit. Returns the number of notes written.
    """
    check_backend_dir(out, backend.name)
    all_notes = load_notes(cfg, set_name)
    shots = select_shots(cfg, all_notes, model)
    shot_ids = {s["id"] for s in shots}
    if shots:
        write_json(Path(out) / f"examples_{model}_{set_name}.json",
                   {"ids": sorted(shot_ids), "hash": shots_hash(shots)})
    # A worked example is never a note to be coded.
    notes = [n for n in all_notes if split in ("all", n["split"]) and n["id"] not in shot_ids]
    if limit:
        notes = notes[:limit]
    path = gen_path(out, model, set_name, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    repair_tail(path)
    fp = fingerprint(cfg, model, mode, backend.name, vocab_hash, shots_hash(shots))
    done: dict[str, dict] = {r["id"]: r for r in read_jsonl(path)}
    text_hash = {n["id"]: sha256_text(n["text"])[:16] for n in notes}
    for r in done.values():
        if r["fp"] != fp or text_hash.get(r["id"], r["note_hash"]) != r["note_hash"]:
            raise RuntimeError(
                f"{path} was made with other settings or data. Use a new RUN folder, "
                "or delete this file."
            )
    d0: dict[str, dict] = {}
    if mode == "D3":
        d0 = {r["id"]: r for r in read_jsonl(gen_path(out, model, set_name, "D0"))}
        lacking = [n["id"] for n in notes if n["id"] not in d0]
        if lacking:
            raise RuntimeError(f"D3 needs D0 first; {len(lacking)} notes have no D0 output.")
        notes = [n for n in notes if invalid_codes(d0[n["id"]], vocab)]
    todo = [n for n in notes if n["id"] not in done]
    logger.info("%s %s %s: %d notes to do, %d already done", model, set_name, mode,
                len(todo), len(notes) - len(todo))
    cap, beams = cfg["decoding"]["max_new_tokens"], cfg["decoding"]["num_beams"]
    for i, n in enumerate(todo, 1):
        if deadline and time.time() > deadline:
            logger.info("Time limit reached: %s %s %s stopped after %d notes", model,
                        set_name, mode, i - 1)
            return i - 1
        asked: list[str] = []
        if mode == "D3":
            asked = invalid_codes(d0[n["id"]], vocab)
            prompt = reask_prompt(n["text"], asked)
        else:
            prompt = coding_prompt(n["text"], shots)
        result = backend.generate(
            prompt, cap, tree=tree if mode in ("D4", "D5") else None,
            num_beams=beams if mode == "D5" else 1,
        )
        append_jsonl(path, {
            "id": n["id"], "set": set_name, "split": n["split"], "model": model, "mode": mode,
            "backend": backend.name, "fp": fp, "note_hash": text_hash[n["id"]],
            "asked": asked, **result.as_dict(),
        })
        if i % 25 == 0 or i == len(todo):
            logger.info("%s %s %s: %d/%d (%.1f s/note last)", model, set_name, mode, i,
                        len(todo), result.seconds)
    return len(todo)
