"""The code tree (paper 3.2, Appendix C): a prefix tree of token IDs over V."""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Iterable, Sequence

END = -1  # marker key inside a node: a code may end here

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


class CodeTree:
    """Allowed next tokens for a list of codes, one per line.

    ``root`` holds each code as tokenised after a line break. ``first_root`` is used only
    for the first line, where the code follows the prompt directly: it also holds the
    leading-space spelling, because some chat formats start the reply with a space token.
    """

    def __init__(self, root: dict, first_root: dict, newline_id: int, eos_ids: Sequence[int],
                 build_seconds: float = 0.0) -> None:
        self.root, self.first_root = root, first_root
        self.newline_id = newline_id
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
        tail = encode([prompt_tail])[0]
        for space in ("", " "):
            enc = encode([prompt_tail + space + c for c in codes])
            # Skip a spelling that the tokenizer merges with the end of the prompt.
            if all(ids[:len(tail)] == tail and len(ids) > len(tail) for ids in enc):
                for ids in enc:
                    insert(first, ids[len(tail):])
        return cls(root, first, newline_id, eos_ids, time.perf_counter() - t0)

    def allowed(self, generated: Sequence[int]) -> list[int]:
        """Token IDs allowed after the tokens generated so far (prompt excluded)."""
        if any(t in self._eos for t in generated):
            return self.eos_ids
        last = -1
        for i in range(len(generated) - 1, -1, -1):
            if generated[i] == self.newline_id:
                last = i
                break
        line = generated[last + 1:]
        node = walk(self.first_root if last < 0 else self.root, line)
        if node is None:          # a dead beam that beam search still carries along
            return self.eos_ids
        out = [t for t in node if t != END]
        if not line:
            return out + self.eos_ids
        if END in node:
            out += [self.newline_id, *self.eos_ids]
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
    return {
        "codes": len(vocab_codes), "codes_unreachable": len(missing), "unreachable": missing[:10],
        "negatives_tested": len(negatives), "negatives_accepted": len(accepted),
        "accepted": accepted[:10], "passed": not missing and not accepted,
    }
