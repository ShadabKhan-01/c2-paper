"""Modes D0-D5, labels, metrics, fate, bootstrap, Holm and verdict (paper 3.3-4.6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from c2.codes import Vocabulary, category, code_length, rule_repair
from c2.data import load_notes
from c2.generate import gen_path
from c2.parse import parse_codes
from c2.utils import MODES, read_jsonl

REMEDIES = ("D2", "D3", "D4", "D5")


class Unfinished(RuntimeError):
    """A model/set whose outputs are not complete yet; it is left out of the tables."""


def label(code: str, gold: list[str], vocab: Vocabulary) -> str:
    if code in gold:
        return "correct"
    return "unsupported" if code in vocab else "invalid"


@dataclass
class NoteResult:
    """One note of one model: codes and cost under every mode."""

    id: str
    length: int | None
    gold: list[str]
    codes: dict[str, list[str]]
    cost: dict[str, dict[str, float]]
    hit_cap: dict[str, bool]
    text: dict[str, str] = field(default_factory=dict)


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def derive_modes(d0: list[str], d3_reply: list[str] | None, d4: list[str], d5: list[str],
                 vocab: Vocabulary) -> dict[str, list[str]]:
    """Code lists of the six modes (paper Table I)."""
    valid = [c for c in d0 if c in vocab]
    repaired = [c if c in vocab else rule_repair(c, vocab) for c in d0]
    return {
        "D0": d0,
        "D1": valid,
        "D2": _unique([c for c in repaired if c]),
        "D3": _unique(valid + [c for c in (d3_reply or []) if c in vocab]),
        "D4": d4,
        "D5": d5,
    }


def _cost(*records: dict) -> dict[str, float]:
    return {
        "calls": len(records),
        "tokens": sum(r["prompt_tokens"] + r["gen_tokens"] for r in records),
        "gen_tokens": sum(r["gen_tokens"] for r in records),
        "seconds": sum(r["seconds"] for r in records),
    }


def load_results(out: Path, cfg: dict, model: str, set_name: str, vocab: Vocabulary,
                 split: str = "test") -> list[NoteResult]:
    """Join raw outputs. Raises Unfinished if any note of the split is missing in any mode."""
    raw = {m: {r["id"]: r for r in read_jsonl(gen_path(out, model, set_name, m))}
           for m in ("D0", "D3", "D4", "D5")}
    results, missing = [], []
    for n in load_notes(cfg, set_name):
        if n["split"] != split:
            continue
        rec = {m: raw[m].get(n["id"]) for m in raw}
        if not all(rec[m] for m in ("D0", "D4", "D5")):
            missing.append(n["id"])
            continue
        parsed = {m: parse_codes(r["text"], r["hit_cap"]) if r else None for m, r in rec.items()}
        needs_d3 = any(c not in vocab for c in parsed["D0"])
        if needs_d3 and rec["D3"] is None:
            missing.append(n["id"])
            continue
        d3 = parsed["D3"] if needs_d3 else None
        base = _cost(rec["D0"])
        results.append(NoteResult(
            id=n["id"], length=n["length"], gold=n["gold"],
            codes=derive_modes(parsed["D0"], d3, parsed["D4"], parsed["D5"], vocab),
            cost={"D0": base, "D1": base, "D2": base,
                  "D3": _cost(rec["D0"], rec["D3"]) if needs_d3 else base,
                  "D4": _cost(rec["D4"]), "D5": _cost(rec["D5"])},
            hit_cap={m: rec[m]["hit_cap"] for m in ("D0", "D4", "D5")},
            text={m: rec[m]["text"] for m in rec if rec[m]},
        ))
    if missing:
        raise Unfinished(f"{model}/{set_name}: {len(missing)} {split} notes are not finished "
                           f"(e.g. {missing[:3]}). Run the generation cell again.")
    return results


def has_outputs(out: Path, model: str, set_name: str) -> bool:
    return gen_path(out, model, set_name, "D0").exists()


# ------------------------------------------------------------------------ metrics


def count_matrix(results: list[NoteResult], mode: str, vocab: Vocabulary) -> np.ndarray:
    """Per note: correct, unsupported, invalid, predicted, gold."""
    rows = []
    for r in results:
        labels = [label(c, r.gold, vocab) for c in r.codes[mode]]
        rows.append([labels.count("correct"), labels.count("unsupported"),
                     labels.count("invalid"), len(labels), len(r.gold)])
    return np.array(rows, dtype=float).reshape(-1, 5)


def _div(a: float, b: float) -> float:
    return a / b if b else float("nan")


def f1(s: np.ndarray) -> float:
    return _div(2 * s[0], s[3] + s[4])     # equals 2PR/(P+R) on pooled counts


def unsupported_rate(s: np.ndarray) -> float:
    return _div(s[1], s[3])


def invalid_rate(s: np.ndarray) -> float:
    return _div(s[2], s[3])


def metrics(results: list[NoteResult], mode: str, vocab: Vocabulary) -> dict[str, float]:
    s = count_matrix(results, mode, vocab).sum(axis=0)
    return {"f1": f1(s), "precision": _div(s[0], s[3]), "recall": _div(s[0], s[4]),
            "unsupported": unsupported_rate(s), "invalid": invalid_rate(s),
            "n_pred": int(s[3]), "n_gold": int(s[4])}


def fate_counts(r: NoteResult, remedy: str, vocab: Vocabulary) -> tuple[int, int, int, int]:
    """(invalid under D0, correct gained, unsupported gained, correct lost) for one note."""
    base, new = set(r.codes["D1"]), set(r.codes[remedy])
    gold = set(r.gold)
    added, lost = new - base, base - new
    invalid = sum(c not in vocab for c in r.codes["D0"])
    return invalid, len(added & gold), len(added - gold), len(lost & gold)


def fate(results: list[NoteResult], remedy: str, vocab: Vocabulary) -> dict[str, int]:
    t = np.array([fate_counts(r, remedy, vocab) for r in results]).reshape(-1, 4).sum(axis=0)
    inv, gain, unsup, lost = (int(x) for x in t)
    return {"invalid": inv, "gained": gain, "unsupported": unsup, "lost": lost,
            "net": gain - lost}


def fate_examples(results: list[NoteResult], vocab: Vocabulary) -> list[dict]:
    """Notes with an invalid D0 code: what D4 wrote, and the gold codes."""
    rows = []
    for r in results:
        invalid = [c for c in r.codes["D0"] if c not in vocab]
        if invalid:
            added = [c for c in r.codes["D4"] if c not in r.codes["D1"]]
            rows.append({"note": r.id, "invalid_D0": " ".join(invalid),
                         "added_D4": " ".join(added), "gold": " ".join(r.gold),
                         "correct_gained": len(set(added) & set(r.gold))})
    return rows


def by_length(results: list[NoteResult], vocab: Vocabulary, lengths: list[int]) -> dict[int, dict]:
    """Table V: D0 invalid rate per note stratum; recall of gold codes by their length."""
    out = {}
    for length in lengths:
        sub = [r for r in results if r.length == length]
        row: dict[str, float] = {"invalid_D0": metrics(sub, "D0", vocab)["invalid"]}
        for mode in ("D0", "D1", "D4"):
            gold = [(r, g) for r in results for g in r.gold if code_length(g) == length]
            row[f"recall_{mode}"] = _div(sum(g in r.codes[mode] for r, g in gold), len(gold))
        out[length] = row
    return out


def near_miss_share(results: list[NoteResult], mode: str, vocab: Vocabulary) -> float:
    total = near = 0
    for r in results:
        cats = {category(g) for g in r.gold}
        for c in r.codes[mode]:
            if label(c, r.gold, vocab) == "unsupported":
                total += 1
                near += category(c) in cats
    return _div(near, total)


def collateral(results: list[NoteResult], vocab: Vocabulary) -> dict[str, float]:
    """Table VI."""
    with_valid = [r for r in results if r.codes["D1"]]
    correct_d1 = [(r, c) for r in results for c in r.codes["D1"] if c in r.gold]
    return {
        "all_kept": _div(sum(set(r.codes["D1"]) <= set(r.codes["D4"]) for r in with_valid),
                         len(with_valid)),
        "correct_lost": _div(sum(c not in r.codes["D4"] for r, c in correct_d1), len(correct_d1)),
        "near_D1": near_miss_share(results, "D1", vocab),
        "near_D4": near_miss_share(results, "D4", vocab),
        "cap_D0": sum(r.hit_cap["D0"] for r in results),
        "cap_D4": sum(r.hit_cap["D4"] for r in results),
        "notes": len(results),
    }


def cost(results: list[NoteResult], mode: str) -> dict[str, float]:
    """Table IX: means per note; milliseconds per generated token."""
    n = len(results)
    tot = {k: sum(r.cost[mode][k] for r in results)
           for k in ("calls", "tokens", "gen_tokens", "seconds")}
    return {"calls": _div(tot["calls"], n), "tokens": _div(tot["tokens"], n),
            "seconds": _div(tot["seconds"], n),
            "ms_per_token": _div(1000 * tot["seconds"], tot["gen_tokens"])}


# --------------------------------------------------------------------- statistics


def bootstrap(stat: Callable[[np.ndarray], float], n: int, B: int, seed: int,
              ci: float) -> dict[str, float]:
    """Resample note indices; ``stat`` maps an index array to the difference."""
    rng = np.random.default_rng(seed)
    diffs = np.array([stat(rng.integers(0, n, n)) for _ in range(B)], dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    if not len(diffs):
        nan = float("nan")
        return {"diff": nan, "lo": nan, "hi": nan, "p": 1.0}
    tail = (1 - ci) / 2 * 100
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"diff": float(stat(np.arange(n))), "lo": float(np.percentile(diffs, tail)),
            "hi": float(np.percentile(diffs, 100 - tail)), "p": float(min(1.0, max(p, 1 / B)))}


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: pvalues[j])):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def hypothesis_tests(results: list[NoteResult], vocab: Vocabulary, cfg: dict) -> dict[str, dict]:
    """H1-H5 for one model on the stress set, plus the unsupported-rate interval (H3)."""
    b = cfg["bootstrap"]
    m = {mode: count_matrix(results, mode, vocab) for mode in MODES}
    n = len(results)
    is_long = np.array([r.length in (6, 7) for r in results])
    is_short = np.array([r.length in (3, 4) for r in results])
    gain = {d: np.array([fate_counts(r, d, vocab)[1] for r in results]) for d in ("D2", "D3")}

    def diff(stat: Callable, a: str, c: str) -> Callable:
        return lambda i: stat(m[a][i].sum(axis=0)) - stat(m[c][i].sum(axis=0))

    def h1(i: np.ndarray) -> float:
        return (invalid_rate(m["D0"][i][is_long[i]].sum(axis=0))
                - invalid_rate(m["D0"][i][is_short[i]].sum(axis=0)))

    stats = {"H1": h1, "H2": diff(f1, "D4", "D1"), "H3": diff(unsupported_rate, "D4", "D1"),
             "H4": lambda i: float((gain["D3"][i] - gain["D2"][i]).sum()),
             "H5": diff(f1, "D5", "D4")}
    return {h: bootstrap(s, n, b["B"], b["seed"], b["ci"]) for h, s in stats.items()}


def status(t: dict[str, float], alpha: float) -> str:
    """An interval containing zero, or Holm p >= alpha, means inconclusive."""
    if not t["holm_p"] < alpha or not (t["lo"] > 0 or t["hi"] < 0):
        return "inconclusive"
    return "supported" if t["lo"] > 0 else "contradicted"


def verdict(h2: dict[str, float], h3: dict[str, float], alpha: float) -> str:
    """The decision rule of 4.4: D4 against D1."""
    if h2["lo"] > 0 and h2["holm_p"] < alpha:
        return "mixed" if h3["lo"] > 0 else "better than deletion"
    if h2["hi"] < 0:
        return "no gain (Micro-F1 lower than deletion)"
    return "no measurable gain over deletion"


def analyze(out: Path, cfg: dict, vocab: Vocabulary) -> dict[str, Any]:
    """Everything the tables need. Models or sets that were not run are left out."""
    alpha = cfg["holm_alpha"]
    res: dict[str, Any] = {"models": {}, "n_tests": 0, "skipped": []}
    tests: dict[str, dict] = {}
    for model in cfg["models"]:
        entry: dict[str, Any] = {}
        for set_name in ("stress", "standard"):
            if not has_outputs(out, model, set_name):
                continue
            try:
                rs = load_results(out, cfg, model, set_name, vocab)
            except Unfinished as e:
                res["skipped"].append(str(e))
                continue
            invalid = [c for r in rs for c in r.codes["D0"] if c not in vocab]
            entry[set_name] = {
                "n_notes": len(rs),
                "metrics": {m: metrics(rs, m, vocab) for m in MODES},
                "cost": {m: cost(rs, m) for m in MODES},
                "fate": {m: fate(rs, m, vocab) for m in REMEDIES},
                "collateral": collateral(rs, vocab),
                "examples": fate_examples(rs, vocab),
                "invalid_D0_headers": sum(c in vocab.headers for c in invalid),
                "invalid_D0": len(invalid),
                "no_code_D0": sum(not r.codes["D0"] for r in rs),
            }
            if set_name == "stress":
                entry[set_name]["by_length"] = by_length(rs, vocab, cfg["stress"]["lengths"])
                tests[model] = hypothesis_tests(rs, vocab, cfg)
        if entry:
            res["models"][model] = entry
    flat = [(m, h) for m in tests for h in tests[m]]
    for (m, h), p in zip(flat, holm([tests[m][h]["p"] for m, h in flat])):
        tests[m][h]["holm_p"] = p
    for m, t in tests.items():
        for h in t:
            t[h]["status"] = status(t[h], alpha)
        res["models"][m]["tests"] = t
        res["models"][m]["verdict"] = verdict(t["H2"], t["H3"], alpha)
    res["n_tests"] = len(flat)
    return res
