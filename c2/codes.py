"""The code list V (paper 3.1): normalisation, membership, descriptions, rule repair."""

from __future__ import annotations

from pathlib import Path

from c2.utils import read_jsonl


def normalize(code: str) -> str:
    """Upper case, dot after the third character."""
    c = code.strip().upper().replace(".", "")
    return f"{c[:3]}.{c[3:]}" if len(c) > 3 else c


def code_length(code: str) -> int:
    """Number of characters without the dot (3 to 7)."""
    return len(code.replace(".", ""))


def category(code: str) -> str:
    return normalize(code)[:3]


class Vocabulary:
    """V as a mapping code -> long description."""

    def __init__(self, descriptions: dict[str, str], headers: set[str] | None = None) -> None:
        self.desc = descriptions
        self.headers = headers or set()   # category headers left out of V
        self.codes = sorted(descriptions)

    @classmethod
    def from_config(cls, cfg: dict) -> "Vocabulary":
        path = Path(cfg["vocab"]["path"])
        if not path.exists():
            raise FileNotFoundError(f"Code list not found: {path} (run from the repo folder)")
        desc: dict[str, str] = {}
        headers: set[str] = set()
        for r in read_jsonl(path):
            code = normalize(r["code"])
            if cfg["vocab"]["billable_only"] and not r["is_billable"]:
                headers.add(code)
            else:
                desc[code] = r["long_desc"]
        return cls(desc, headers)

    def __contains__(self, code: str) -> bool:
        return normalize(code) in self.desc

    def __len__(self) -> int:
        return len(self.desc)


def rule_repair(code: str, vocab: Vocabulary) -> str | None:
    """D2 (paper Table I): drop trailing characters until the string is in V, else None."""
    c = normalize(code).replace(".", "")
    while len(c) > 3:
        c = c[:-1]
        if normalize(c) in vocab:
            return normalize(c)
    return None
