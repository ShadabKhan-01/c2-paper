"""Model output -> list of codes (paper 4.6, stage 3)."""

from __future__ import annotations

import re

from c2.codes import normalize

_MARKER = re.compile(r"^\s*([-*•]|\d+[.)])\s*")
# A code-shaped string anywhere in a line. With a dot up to 8 characters may follow, so
# over-long invented codes are seen (and counted as invalid) rather than ignored.
_CODE = re.compile(
    r"(?<![A-Za-z0-9.])"
    r"([A-Za-z][0-9][0-9ABab](?:\.[0-9A-Za-z]{1,8}|[0-9A-Za-z]{1,4})?)"
    r"(?![A-Za-z0-9])(?!\.[A-Za-z0-9])"
)


def complete_text(text: str, hit_cap: bool) -> str:
    """If the token cap cut the output, drop the unfinished last item.

    An item ends at a line break or a comma, the two separators the code tree allows.
    """
    if not hit_cap:
        return text
    return text[:max(text.rfind("\n"), text.rfind(","), 0)]


def parse_codes(text: str, hit_cap: bool = False) -> list[str]:
    """Normalised codes in order of first appearance; repeated codes count once.

    Models also write "Gout (M10.0)" or "1. I10", so codes are taken anywhere in a line.
    A 3-character token straight after a word ("Vitamin B12") is text, not a code.
    Nothing is repaired here.
    """
    found: list[str] = []
    for line in complete_text(text, hit_cap).splitlines():
        marker = _MARKER.match(line)
        start = marker.end() if marker else 0
        for m in _CODE.finditer(line, start):
            before = line[start:m.start(1)].rstrip()
            if len(m.group(1)) == 3 and before and before[-1].isalpha():
                continue
            code = normalize(m.group(1))
            if code not in found:
                found.append(code)
    return found
