"""The code tree (paper 3.2, Appendix C): a prefix tree of token IDs over V."""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Iterable, Sequence

END = -1  # marker key inside a node: a code may end here
TREE_VERSION = 2  # 2: a comma may separate codes (1: line break only)

Encode = Callable[[list[str]], list[list[int]]]


def insert(root: dict, ids: Sequence[int]) -> None:
    node = root
    for t in ids:
        node = node.setdefault(t, {})
    node[END] = True


def walk(root: dict, ids: Iterable[int]) -> dict | None:
    node: dict | None = root
    for t in ids:
        if t == END or node is None or t not in node:
            return None
        node = node[t]
    return node


def count_nodes(root: dict) -> int:
    total, stack = 0, [root]
    while stack:
        node = stack.pop()
        total += 1
        stack.extend(v for k, v in node.items() if k != END)
    return total


def count_inner_ends(root: dict) -> int:
    """Codes whose token sequence is the start of another code's sequence (Table II)."""
    total, stack = 0, [root]
    while stack:
        node = stack.pop()
        if END in node and len(node) > 1:
            total += 1
        stack.extend(v for k, v in node.items() if k != END)
    return total


COMMA_CTX = "I10,"   # a valid code followed by a comma, to find how a comma is tokenised


def _spellings(encode: Encode, context: str, codes: Sequence[str]) -> list[list[int]] | None:
    """Token IDs of each code (bare and after a space) written right after ``context``.

    A spelling that the tokenizer merges with the end of ``context`` is skipped; None if
    neither spelling can be used.
    """
    ctx = encode([context])[0]
    out: list[list[int]] = []
    for space in ("", " "):
        enc = encode([context + space + c for c in codes])
        if all(ids[:len(ctx)] == ctx and len(ids) > len(ctx) for ids in enc):
            out += [ids[len(ctx):] for ids in enc]
    return out or None


class CodeTree:
    """Allowed next tokens for a list of codes separated by line breaks or commas.

    ``root`` holds each code as tokenised after a line break. ``first_root`` is used for the
    first code, which follows the prompt directly, and ``comma_root`` for a code after a
    comma; both also hold the leading-space spelling ("J18.9, E86.0"). After a complete
    code the model may write a line break, a comma, or the end token.
    """

    def __init__(self, root: dict, first_root: dict, newline_id: int, eos_ids: Sequence[int],
                 build_seconds: float = 0.0, comma_root: dict | None = None,
                 comma_id: int | None = None) -> None:
        self.root, self.first_root, self.comma_root = root, first_root, comma_root
        self.newline_id, self.comma_id = newline_id, comma_id
        self.eos_ids = list(eos_ids)
        self._eos = set(eos_ids)
        self.build_seconds = build_seconds

    @classmethod
    def build(cls, codes: Sequence[str], encode: Encode, eos_ids: Sequence[int],
              prompt_tail: str) -> "CodeTree":
        """Build from a tokenizer. ``encode`` maps texts to IDs without special tokens."""
        t0 = time.perf_counter()
        ctx = encode(["\n"])[0]
        newline_id, n = ctx[-1], len(ctx)
        root: dict = {}
        first: dict = {}
        for code, ids in zip(codes, encode(["\n" + c for c in codes])):
            if ids[:n] != ctx or len(ids) <= n:
                raise ValueError(f"Tokenizer merges the line break with code {code}")
            insert(root, ids[n:])
            insert(first, ids[n:])
        for ids in _spellings(encode, prompt_tail, codes) or []:
            insert(first, ids)
        comma_root: dict | None = None
        comma_id: int | None = None
        before, with_comma = encode([COMMA_CTX[:-1], COMMA_CTX])
        after_comma = _spellings(encode, COMMA_CTX, codes)
        if with_comma[:-1] == before and after_comma:
            comma_id, comma_root = with_comma[-1], {}
            for ids in after_comma:
                insert(comma_root, ids)
        return cls(root, first, newline_id, eos_ids, time.perf_counter() - t0, comma_root,
                   comma_id)

    def allowed(self, generated: Sequence[int]) -> list[int]:
        """Token IDs allowed after the tokens generated so far (prompt excluded)."""
        if any(t in self._eos for t in generated):
            return self.eos_ids
        last, sep = -1, None
        for i in range(len(generated) - 1, -1, -1):
            if generated[i] in (self.newline_id, self.comma_id):
                last, sep = i, generated[i]
                break
        item = generated[last + 1:]
        start = {None: self.first_root, self.newline_id: self.root}.get(sep, self.comma_root)
        node = walk(start, item) if start is not None else None
        if node is None:          # a dead beam that beam search still carries along
            return self.eos_ids
        out = [t for t in node if t != END]
        if not item:
            return out if sep == self.comma_id and sep is not None else out + self.eos_ids
        if END in node:
            out.append(self.newline_id)
            if self.comma_id is not None:
                out.append(self.comma_id)
            out += self.eos_ids
        return out

    def hook(self, prompt_len: int) -> Callable[[int, Any], list[int]]:
        """The function passed to ``generate(prefix_allowed_tokens_fn=...)``."""
        return lambda batch_id, input_ids: self.allowed(input_ids[prompt_len:].tolist())


def check_tree(tree: CodeTree, vocab_codes: Sequence[str], encode: Encode,
               decode: Callable[[list[int]], str], n_negative: int, seed: int) -> dict[str, Any]:
    """Appendix C tests: every code in V is reachable; a sample outside V is not."""
    n = len(encode(["\n"])[0])
    missing = []
    for code, ids in zip(vocab_codes, encode(["\n" + c for c in vocab_codes])):
        ids = ids[n:]
        ok = all(t in tree.allowed([tree.newline_id, *ids[:i]]) for i, t in enumerate(ids))
        node = walk(tree.root, ids)
        if not ok or node is None or END not in node or decode(ids).strip() != code:
            missing.append(code)
    rng, vset = random.Random(seed), set(vocab_codes)
    negatives: list[str] = []
    while len(negatives) < n_negative:
        c = list(rng.choice(vocab_codes))
        i = rng.choice([j for j, ch in enumerate(c) if ch != "."])
        c[i] = rng.choice("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ")
        if "".join(c) not in vset:
            negatives.append("".join(c))
    accepted = []
    for s, ids in zip(negatives, encode(["\n" + s for s in negatives])):
        node = walk(tree.root, ids[n:])
        if node is not None and END in node:
            accepted.append(s)
    comma_missing: list[str] = []
    if tree.comma_id is not None:
        # "I10, <code>" after a line break: every step allowed, and the code may end there.
        head = [tree.newline_id, *encode(["\n" + COMMA_CTX[:-1]])[0][n:], tree.comma_id]
        k = len(encode([COMMA_CTX])[0])
        for code, ids in zip(vocab_codes, encode([COMMA_CTX + " " + c for c in vocab_codes])):
            ids = ids[k:]
            ok = all(t in tree.allowed([*head, *ids[:i]]) for i, t in enumerate(ids))
            if not ok or tree.newline_id not in tree.allowed([*head, *ids]):
                comma_missing.append(code)
        for s, ids in zip(negatives, encode([COMMA_CTX + " " + s for s in negatives])):
            node = walk(tree.comma_root, ids[k:])
            if node is not None and END in node:
                accepted.append(s)
    return {
        "codes": len(vocab_codes), "codes_unreachable": len(missing), "unreachable": missing[:10],
        "comma_separator": tree.comma_id is not None,
        "codes_unreachable_after_comma": len(comma_missing),
        "unreachable_after_comma": comma_missing[:10],
        "negatives_tested": len(negatives), "negatives_accepted": len(accepted),
        "accepted": accepted[:10],
        "passed": not missing and not comma_missing and not accepted
        and tree.comma_id is not None,
    }
