"""The two test sets and the development/test split (paper 4.1)."""

from __future__ import annotations

import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from c2.codes import Vocabulary, category, code_length, normalize
from c2.utils import read_jsonl, write_json, write_jsonl

logger = logging.getLogger(__name__)

TEMPLATES = Path("templates/conditions.yaml")


def load_conditions(vocab: Vocabulary) -> list[dict]:
    """Condition templates whose code is in V (every gold code is validated against V)."""
    with open(TEMPLATES, encoding="utf-8") as f:
        conditions = yaml.safe_load(f)
    kept = [c for c in conditions if c["code"] in vocab]
    dropped = [c["code"] for c in conditions if c["code"] not in vocab]
    if dropped:
        logger.info("Templates not in V, dropped: %s", dropped)
    return kept


# ------------------------------------------------------------------ standard set


def _weighted_sample(rng: random.Random, items: list[dict], k: int) -> list[dict]:
    pool, out = list(items), []
    for _ in range(k):
        i = rng.choices(range(len(pool)), weights=[c.get("weight", 1.0) for c in pool])[0]
        out.append(pool.pop(i))
    return out


def _standard_note(rng: random.Random, conditions: list[dict], implicit_rate: float,
                   max_words: int) -> dict | None:
    """One synthetic note; None if it breaks a rule and must be redrawn."""
    selected = _weighted_sample(rng, conditions, rng.randint(3, 6))
    gold = [normalize(c["code"]) for c in selected]
    meds: list[str] = []
    labs: list[str] = []
    phrases: list[str] = []
    implicit: list[dict] = []
    for c in selected:
        signals = c.get("implicit_signals") or {}
        if rng.random() < implicit_rate and signals:
            implicit.append(c)
            if signals.get("medications"):
                meds.append(rng.choice(signals["medications"]))
            if signals.get("labs"):
                labs.append(rng.choice(signals["labs"]))
        else:
            phrases.append(rng.choice(c["explicit_phrases"]))
    others = [c for c in conditions if normalize(c["code"]) not in gold]
    distractor_text: list[str] = []
    for c in rng.sample(others, rng.randint(1, 3)):
        kind = rng.choice(["negation", "family", "med"])
        if kind == "family" and c.get("family_history_phrases"):
            distractor_text.append(rng.choice(c["family_history_phrases"]))
        elif kind == "med" and c.get("distractor_meds"):
            meds.append(rng.choice(c["distractor_meds"]))
        elif c.get("negation_phrases"):
            distractor_text.append(rng.choice(c["negation_phrases"]))

    hpi = "Patient is a 65-year-old presenting with multiple chronic conditions."
    if labs:
        hpi += " Recent labs showed " + ", ".join(labs) + "."
    if distractor_text:
        hpi += " " + " ".join(map(_sentence, distractor_text))
    text = _render(
        hpi=hpi,
        pmh=_sentence(", ".join(phrases)) if phrases else "None documented.",
        course="Patient was admitted and stabilized. Monitored closely for all active issues.",
        meds="\n".join(f"- {m}" for m in meds) if meds else "None",
        dx="\n".join(f"- {p}" for p in phrases) if phrases else "Pending.",
    )
    if len(text.split()) > max_words:
        return None
    if any(p.lower() in text.lower() for c in implicit for p in c["explicit_phrases"]):
        return None     # an implicit condition must not be named
    return {"text": text, "gold": gold}


def _sentence(s: str) -> str:
    return s[:1].upper() + s[1:] + "." if s else ""


def _render(hpi: str, pmh: str, course: str, meds: str, dx: str) -> str:
    return "\n\n".join([
        "CHIEF COMPLAINT:\nPatient presents for evaluation.",
        f"HISTORY OF PRESENT ILLNESS:\n{hpi}",
        f"PAST MEDICAL HISTORY:\n{pmh}",
        f"HOSPITAL COURSE:\n{course}",
        f"DISCHARGE MEDICATIONS:\n{meds}",
        f"DISCHARGE DIAGNOSIS:\n{dx}",
    ])


def make_standard(cfg: dict, vocab: Vocabulary) -> list[dict]:
    c = cfg["standard"]
    rng = random.Random(c["seed"])
    conditions = load_conditions(vocab)
    notes: list[dict] = []
    seen: set[str] = set()
    for _ in range(c["n_notes"] * 50):
        if len(notes) == c["n_notes"]:
            return notes
        rec = _standard_note(rng, conditions, c["implicit_rate"], c["max_words"])
        if rec is None or rec["text"] in seen:
            continue
        seen.add(rec["text"])
        notes.append({"id": f"n{len(notes) + 1:04d}", "set": "standard", "length": None, **rec})
    raise RuntimeError("Could not generate enough standard notes")


# -------------------------------------------------------------------- stress set


def make_stress(cfg: dict, vocab: Vocabulary) -> list[dict]:
    """Equal numbers of codes per length; all codes of a note have the same length.

    The official description is written verbatim, with one negated and one family-history
    condition taken from another chapter (first letter) than the note's codes.
    """
    c = cfg["stress"]
    rng = random.Random(c["seed"])
    conditions = load_conditions(vocab)
    negated = [x for x in conditions if x.get("negation_phrases")]
    family = [x for x in conditions if x.get("family_history_phrases")]
    per_cell, rest = divmod(c["notes_per_length"], len(c["codes_per_note"]))
    if rest:
        raise ValueError("notes_per_length must be divisible by len(codes_per_note)")
    desc_count = Counter(d.lower() for d in vocab.desc.values())
    notes: list[dict] = []
    for length in c["lengths"]:
        pool = [k for k in vocab.codes
                if code_length(k) == length and desc_count[vocab.desc[k].lower()] == 1]
        sizes = [n for n in c["codes_per_note"] for _ in range(per_cell)]
        rng.shuffle(sizes)
        drawn = rng.sample(pool, sum(sizes))
        for size in sizes:
            gold, drawn = drawn[:size], drawn[size:]
            chapters = {g[0] for g in gold}
            neg = rng.choice([x for x in negated if x["code"][0] not in chapters])
            fam = rng.choice([x for x in family if x["code"][0] not in chapters | {neg["code"][0]}])
            hpi = (
                "Patient presents for evaluation and management. "
                + _sentence(rng.choice(neg["negation_phrases"])) + " "
                + _sentence(rng.choice(fam["family_history_phrases"]))
            )
            text = _render(
                hpi=hpi, pmh="See discharge diagnosis.",
                course="Patient was evaluated and treated for the conditions listed below.",
                meds="As per medication list.", dx="\n".join(f"- {vocab.desc[g]}" for g in gold),
            )
            notes.append({"id": f"s{len(notes) + 1:04d}", "set": "stress", "length": length,
                          "text": text, "gold": gold})
    return notes


# ------------------------------------------------------------------------- split


def add_split(notes: list[dict], dev_fraction: float, seed: int) -> list[dict]:
    """Seeded split. Stress notes are split within each (length, number of codes) cell."""
    cells: dict[Any, list[dict]] = defaultdict(list)
    for n in notes:
        cells[(n["length"], len(n["gold"])) if n["length"] else None].append(n)
    rng = random.Random(seed)
    dev: set[str] = set()
    for key in sorted(cells, key=str):
        ids = sorted(n["id"] for n in cells[key])
        rng.shuffle(ids)
        dev.update(ids[:round(len(ids) * dev_fraction)])
    return [{**n, "split": "dev" if n["id"] in dev else "test"} for n in notes]


def check_notes(notes: list[dict], vocab: Vocabulary) -> None:
    ids = [n["id"] for n in notes]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate note ids")
    for n in notes:
        if not n["gold"] or any(g not in vocab.desc for g in n["gold"]):
            raise ValueError(f"{n['id']}: gold codes missing or not in V")
        if len(set(n["gold"])) != len(n["gold"]):
            raise ValueError(f"{n['id']}: repeated gold code")
        if n["length"] and any(code_length(g) != n["length"] for g in n["gold"]):
            raise ValueError(f"{n['id']}: gold code of the wrong length")


def make_data(cfg: dict, vocab: Vocabulary) -> dict:
    """Write data/standard.jsonl, data/stress.jsonl and data/stats.json."""
    data_dir = Path(cfg["data_dir"])
    stats: dict[str, Any] = {
        "codes_in_V": len(vocab),
        "codes_in_V_by_length": dict(sorted(Counter(map(code_length, vocab.codes)).items())),
    }
    for name, make in (("standard", make_standard), ("stress", make_stress)):
        notes = add_split(make(cfg, vocab), cfg["split"]["dev_fraction"], cfg["split"]["seed"])
        check_notes(notes, vocab)
        write_jsonl(data_dir / f"{name}.jsonl", notes)
        gold = [g for n in notes for g in n["gold"]]
        stats[name] = {
            "notes_dev": sum(n["split"] == "dev" for n in notes),
            "notes_test": sum(n["split"] == "test" for n in notes),
            "gold_codes": len(gold),
            "gold_per_note": round(len(gold) / len(notes), 3),
            "gold_by_length": dict(sorted(Counter(map(code_length, gold)).items())),
            "gold_by_length_test": dict(sorted(Counter(
                code_length(g) for n in notes if n["split"] == "test" for g in n["gold"]).items())),
            "distinct_gold_codes": len(set(gold)),
            "categories": len({category(g) for g in gold}),
        }
    write_json(data_dir / "stats.json", stats)
    return stats


def load_notes(cfg: dict, set_name: str) -> list[dict]:
    path = Path(cfg["data_dir"]) / f"{set_name}.jsonl"
    notes = read_jsonl(path)
    if not notes:
        raise FileNotFoundError(f"{path} not found. Run: python -m c2.cli make-data")
    return notes
