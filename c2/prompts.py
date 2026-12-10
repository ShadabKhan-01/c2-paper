"""The exact prompts (paper Appendix A).

Two prompting styles, chosen by ``prompting.style`` in the config:

* ``zero_shot`` (version 1): the coding prompt alone.
* ``few_shot`` (version 2): the same instruction followed by k worked examples. As in the
  authors' prompting study, the examples are fixed once by seed and are the same for every
  note; they are drawn from the development split of the same test set, so no test note is
  ever shown as an example.

The re-ask prompt (D3) is the same in both versions.
"""

from __future__ import annotations

import random

from c2.utils import sha256_text

CODING = (
    "You are a clinical coder. Read the note and list the ICD-10-CM diagnosis codes it "
    "supports, one per line, code only, and nothing else. Note:\n{note}"
)
FEW_SHOT = (
    "You are a clinical coder. Read the note and list the ICD-10-CM diagnosis codes it "
    "supports, one per line, code only, and nothing else.\n\nWorked examples:\n\n{examples}"
    "\n\nNote:\n{note}\nCodes:"
)
SHOT = "Note:\n{note}\nCodes:\n{codes}"
REASK = (
    "Note:\n{note}\n\nThese codes you gave do not exist in ICD-10-CM: {codes}. For each, give "
    "the valid ICD-10-CM code you meant, one per line, code only. If you cannot, write nothing "
    "for it."
)
PROMPTS_HASH = sha256_text(CODING + REASK)[:16]


def prompt_style(cfg: dict) -> dict:
    """The ``prompting`` section of the config; zero-shot when it is absent."""
    p = cfg.get("prompting") or {"style": "zero_shot"}
    if p["style"] not in ("zero_shot", "few_shot"):
        raise ValueError(f"prompting.style must be zero_shot or few_shot, not {p['style']}")
    return p


def n_shots(cfg: dict, model: str | None = None) -> int:
    """Number of worked examples: ``prompting.k``, or the model's own ``shots`` if it sets one."""
    p = prompt_style(cfg)
    if p["style"] == "zero_shot":
        return 0
    own = cfg["models"].get(model, {}).get("shots") if model else None
    return own or p["k"]


def select_shots(cfg: dict, notes: list[dict], model: str | None = None) -> list[dict]:
    """The worked examples for one test set and model: [] for zero-shot.

    The development notes are put in one order fixed by seed and the first k are taken, so a
    model with fewer examples sees a subset of the others' examples. Development notes only,
    so a test note is never an example.
    """
    k = n_shots(cfg, model)
    if not k:
        return []
    dev = sorted((n for n in notes if n["split"] == "dev"), key=lambda n: n["id"])
    if len(dev) < k:
        raise ValueError(f"Need {k} development notes for the examples, found {len(dev)}")
    order = random.Random(prompt_style(cfg)["seed"]).sample(dev, len(dev))
    return sorted(order[:k], key=lambda n: n["id"])


def render_shots(shots: list[dict]) -> str:
    return "\n\n".join(SHOT.format(note=s["text"], codes="\n".join(s["gold"])) for s in shots)


def shots_hash(shots: list[dict]) -> str | None:
    """Hash of the few-shot text; None for zero-shot (keeps version-1 fingerprints unchanged)."""
    return sha256_text(FEW_SHOT + render_shots(shots))[:16] if shots else None


def coding_prompt(note: str, shots: list[dict] | None = None) -> str:
    if not shots:
        return CODING.format(note=note)
    return FEW_SHOT.format(examples=render_shots(shots), note=note)


def reask_prompt(note: str, invalid: list[str]) -> str:
    return REASK.format(note=note, codes=", ".join(invalid))
