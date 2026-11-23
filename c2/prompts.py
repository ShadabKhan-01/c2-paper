"""The exact prompts (paper Appendix B)."""

from __future__ import annotations

from c2.utils import sha256_text

CODING = (
    "You are a clinical coder. Read the note and list the ICD-10-CM diagnosis codes it "
    "supports, one per line, code only, and nothing else. Note:\n{note}"
)
REASK = (
    "Note:\n{note}\n\nThese codes you gave do not exist in ICD-10-CM: {codes}. For each, give "
    "the valid ICD-10-CM code you meant, one per line, code only. If you cannot, write nothing "
    "for it."
)
PROMPTS_HASH = sha256_text(CODING + REASK)[:16]


def coding_prompt(note: str) -> str:
    return CODING.format(note=note)


def reask_prompt(note: str, invalid: list[str]) -> str:
    return REASK.format(note=note, codes=", ".join(invalid))
