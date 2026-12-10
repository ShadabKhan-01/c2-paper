"""Tables II-X, Figure 1 and the in-text numbers (paper section 5), as .md and .csv."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any

from c2.prompts import prompt_style
from c2.utils import MODE_NAMES, MODES, SETS, write_json, write_text

DASH = "—"


def num(x: Any, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return DASH
    return f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def ci(t: dict, digits: int = 3) -> str:
    return f"{t['diff']:+.{digits}f} [{t['lo']:+.{digits}f}, {t['hi']:+.{digits}f}]"


def save(reports: Path, name: str, title: str, header: list[str], rows: list[list[str]],
         notes: str = "") -> str:
    md = [f"**{title}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    if notes:
        md += ["", notes]
    write_text(reports / f"{name}.md", "\n".join(md) + "\n")
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows([header, *rows])
    write_text(reports / f"{name}.csv", buf.getvalue())
    return name


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def make_tables(out: Path, cfg: dict, res: dict[str, Any], data_stats: dict) -> list[str]:
    """Write every table. Cells that were not computed are a dash."""
    rep = out / "reports"
    models = list(cfg["models"])
    short = {m: cfg["models"][m]["short"] for m in models}
    disp = {m: cfg["models"][m]["display"] for m in models}
    made: list[str] = []

    def get(model: str, *keys: Any) -> Any:
        cur: Any = res["models"].get(model)
        for k in keys:
            if cur is None:
                return None
            cur = cur.get(k)
        return cur

    # Table II
    rows = [["Codes in V", str(data_stats["codes_in_V"])],
            ["Codes in V by length 3 / 4 / 5 / 6 / 7",
             " / ".join(str(v) for v in data_stats["codes_in_V_by_length"].values())]]
    st, sr = data_stats["standard"], data_stats["stress"]
    rows.append(["Standard set: notes (development / test); gold codes per note",
                 f"{st['notes_dev']} / {st['notes_test']}; {st['gold_per_note']}"])
    rows.append(["Stress set: notes (development / test); gold codes per length 3 / 4 / 5 / 6 / 7",
                 f"{sr['notes_dev']} / {sr['notes_test']}; "
                 + " / ".join(str(v) for v in sr["gold_by_length"].values())])
    for m in models:
        t = read_json(out / f"tree_{m}.json")
        rows.append([f"Tree nodes, {short[m]} tokenizer; build time (s)",
                     f"{t['nodes']}; {num(t['build_seconds'], 1)}" if t else DASH])
    inner = [(short[m], read_json(out / f"tree_{m}.json")) for m in models]
    rows.append(["Codes whose token sequence is a prefix of another code's sequence (count)",
                 "; ".join(f"{s}: {t['inner_ends'] if t else DASH}" for s, t in inner)])
    made.append(save(rep, "table_II", "TABLE II. DATA AND CODE TREES", ["Quantity", "Value"], rows))

    # Table III (stress) and the same figures on the standard set
    cols = ["f1", "precision", "recall", "unsupported", "invalid"]
    head = ["Mode", "Micro-F1", "Precision", "Recall", "Unsupp. rate", "Invalid rate"]
    for set_name in SETS:
        for i, m in enumerate(models):
            met = get(m, set_name, "metrics")
            rows = [[MODE_NAMES[d], *(num(met[d][c]) if met else DASH for c in cols)] for d in MODES]
            tag = "III" if set_name == "stress" else "III_standard"
            made.append(save(
                rep, f"table_{tag}_{'abcde'[i] if i < 5 else m}_{m}",
                f"TABLE III({'abcde'[i] if i < 5 else m}). {set_name.upper()} SET, {disp[m]}", head, rows,
                "Invalid rate is 0 for D1 to D5 by construction; it is not a finding."))

    # Table IV
    rows = []
    for m in models:
        for d in ("D2", "D3", "D4", "D5"):
            f = get(m, "stress", "fate", d)
            rows.append([f"{MODE_NAMES[d]}, {short[m]}",
                         *(num(f[k]) if f else DASH
                           for k in ("invalid", "gained", "unsupported", "lost", "net"))])
    made.append(save(
        rep, "table_IV", "TABLE IV. FATE OF THE CODES THAT WERE INVALID UNDER D0 (STRESS SET)",
        ["Remedy, model", "Invalid under D0", "Correct codes gained", "Unsupported gained",
         "Correct codes lost", "Net correct"], rows, "Net correct = gained - lost."))
    ex = [[short[m], *(str(e[k]) for k in ("note", "invalid_D0", "added_D4", "gold",
                                           "correct_gained"))]
          for m in models for e in (get(m, "stress", "examples") or [])]
    made.append(save(rep, "fate_examples", "Every stress note with an invalid D0 code",
                     ["Model", "Note", "Invalid under D0", "Added by D4", "Gold",
                      "Correct gained"], ex))

    # Table V
    lengths = cfg["stress"]["lengths"]
    for i, m in enumerate(models):
        bl = get(m, "stress", "by_length")
        rows = [[name, *(num(bl[k][key]) if bl else DASH for k in lengths)] for name, key in (
            ("Invalid Code Rate, D0", "invalid_D0"), ("Recall, D0", "recall_D0"),
            ("Recall, D1 Deletion", "recall_D1"), ("Recall, D4 Constrained", "recall_D4"))]
        made.append(save(rep, f"table_V_{'abcde'[i] if i < 5 else m}_{m}",
                         f"TABLE V({'abcde'[i] if i < 5 else m}). BY CODE LENGTH, {disp[m]}",
                         ["Measure", *(f"{k} chars" for k in lengths)], rows))

    # Table VI
    def col(m: str, key: str) -> str:
        c = get(m, "stress", "collateral")
        return num(c[key]) if c else DASH

    def caps(m: str) -> str:
        c = get(m, "stress", "collateral")
        return f"{c['cap_D0']} / {c['cap_D4']} of {c['notes']}" if c else DASH

    rows = [[name, *(col(m, key) for m in models)] for name, key in (
        ("Notes whose valid D0 codes are all kept under D4 (share)", "all_kept"),
        ("Correct D1 codes lost under D4 (share of correct D1 codes)", "correct_lost"),
        ("Near-miss share among unsupported codes, D1", "near_D1"),
        ("Near-miss share among unsupported codes, D4", "near_D4"))]
    rows.append(["Outputs that hit the token cap, D0 / D4", *(caps(m) for m in models)])
    made.append(save(rep, "table_VI", "TABLE VI. COLLATERAL CHANGE AND NEAR MISSES (STRESS SET)",
                     ["Measure", *(short[m] for m in models)], rows,
                     "First row: share of the notes that have at least one valid D0 code."))

    # Table VII
    rows = []
    for m in models:
        t = get(m, "tests")
        rows.append([disp[m], *([f"{ci(t['H2'])}; p = {num(t['H2']['holm_p'])}", ci(t["H3"]),
                                 get(m, "verdict")] if t else [DASH] * 3)])
    holm_note = f"Holm adjustment over {res['n_tests']} p-values."
    if res["n_tests"] != 5 * len(models):
        holm_note += " NOT FINAL: not every model has been run."
    made.append(save(rep, "table_VII",
                     "TABLE VII. CONSTRAINED DECODING (D4) MINUS DELETION (D1), STRESS SET",
                     ["Model", "Δ Micro-F1 [95% CI]; Holm p", "Δ Unsupp. rate [95% CI]", "Verdict"],
                     rows, holm_note))

    # Table VIII (D1 is added, as the paper asks for the D1 figures beside it)
    head = ["Measure"] + [f"{short[m]}, {x}" for m in models
                          for x in ("old (D0)", "new (D4)", "deletion (D1)")]
    rows = []
    for name, key in (("Invalid Code Rate", "invalid"), ("Unsupported Code Rate", "unsupported"),
                      ("Precision", "precision"), ("Recall", "recall"), ("Micro-F1", "f1")):
        rows.append([name, *(num(get(m, "stress", "metrics", d, key)) for m in models
                             for d in ("D0", "D4", "D1"))])
    rows.append(["Seconds per note", *(num(get(m, "stress", "cost", d, "seconds"), 2)
                                       for m in models for d in ("D0", "D4", "D1"))])
    made.append(save(rep, "table_VIII", "TABLE VIII. OLD VERSUS NEW (STRESS SET)", head, rows))

    # Table IX
    for m in models:
        c = get(m, "stress", "cost")
        rows = [[MODE_NAMES[d], *([num(c[d]["calls"], 2), num(c[d]["tokens"], 1),
                                   num(c[d]["seconds"], 2), num(c[d]["ms_per_token"], 1)]
                                  if c else [DASH] * 4)] for d in MODES]
        made.append(save(rep, f"table_IX_{m}", f"TABLE IX. COST PER NOTE (STRESS SET), {disp[m]}",
                         ["Mode", "Model calls", "Tokens", "Seconds", "ms per generated token"],
                         rows, "Tokens = prompt + generated. D1 and D2 reuse the D0 text."))

    # Table X
    rows = []
    for h, text, where in (
        ("H1", "Invalid rate higher for long codes", "Table V"),
        ("H2", "Micro-F1: D4 above D1", "Table VII"),
        ("H3", "Unsupported rate: D4 above D1", "Table VII"),
        ("H4", "Correct gained: D3 above D2", "Table IV"),
        ("H5", "Micro-F1: D5 above D4", "Table III"),
    ):
        for m in models:
            t = get(m, "tests", h)
            rows.append([f"{h}  {text}", short[m], t["status"] if t else DASH,
                         f"{where}: {ci(t, 1 if h == 'H4' else 3)}; Holm p = {num(t['holm_p'])}"
                         if t else DASH])
    made.append(save(rep, "table_X", "TABLE X. STATUS OF THE HYPOTHESES",
                     ["Hypothesis", "Model", "Result", "Evidence"], rows, holm_note))
    write_json(out / "results.json", res)
    return made


def make_figure(out: Path, cfg: dict, res: dict[str, Any]) -> Path:
    """Figure 1: recall by code length (D0, D1, D4) with the D0 invalid rate as bars."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in cfg["models"] if "by_length" in res["models"].get(m, {}).get("stress", {})]
    if not models:
        raise RuntimeError("No stress-set results yet.")
    lengths = cfg["stress"]["lengths"]
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 3.6), sharey=True,
                             squeeze=False)
    for ax, m in zip(axes[0], models):
        bl = res["models"][m]["stress"]["by_length"]
        ax.bar(lengths, [bl[k]["invalid_D0"] for k in lengths], width=0.6, color="0.85",
               label="Invalid Code Rate, D0")
        for mode, style, color in (("D0", "o-", "#1f77b4"), ("D1", "s--", "#ff7f0e"),
                                   ("D4", "^-", "#2ca02c")):
            ax.plot(lengths, [bl[k][f"recall_{mode}"] for k in lengths], style, color=color,
                    label=f"Recall, {mode}")
        ax.set_title(cfg["models"][m]["display"], fontsize=10)
        ax.set_xlabel("Code length (characters)")
        ax.set_xticks(lengths)
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("Share")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    path = out / "reports" / "fig1_length.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def prompting_line(cfg: dict) -> str:
    p = prompt_style(cfg)
    if p["style"] == "zero_shot":
        return "zero-shot"
    own = [f"{cfg['models'][m]['short']} {cfg['models'][m]['shots']}" for m in cfg["models"]
           if cfg["models"][m].get("shots")]
    return (f"few-shot, {p['k']} worked examples per set"
            + (f" ({', '.join(own)}: the first of the same examples)" if own else "")
            + f", fixed by seed {p['seed']}, drawn from the development split; "
            "D3 re-ask prompt unchanged")


def make_paper_numbers(out: Path, cfg: dict, res: dict[str, Any], vocab_hash: str) -> str:
    """In-text numbers: settings, rates, and the shares of section 5.2."""
    q, d = cfg["quantisation"], cfg["decoding"]
    lines = [
        "# In-text numbers", "",
        f"- Code list file SHA-256: {vocab_hash}; billable codes only: {cfg['vocab']['billable_only']}",
        f"- Seeds: standard {cfg['standard']['seed']}, stress {cfg['stress']['seed']}, "
        f"split {cfg['split']['seed']}, bootstrap {cfg['bootstrap']['seed']} "
        f"(B = {cfg['bootstrap']['B']})",
        f"- Prompting: {prompting_line(cfg)}",
        f"- Token cap: {d['max_new_tokens']}; beams (D5): {d['num_beams']}; "
        f"quantisation: {q['type']}, {q['compute_dtype']}, double {q['double_quant']}",
    ]
    for m, e in res["models"].items():
        lines += ["", f"## {cfg['models'][m]['display']}"]
        info = read_json(out / f"meta_{m}.json") or {}
        lines += [f"- {k}: {v}" for k, v in info.items()]
        for set_name in SETS:
            s = e.get(set_name)
            if not s:
                continue
            d0, f4 = s["metrics"]["D0"], s["fate"]["D4"]
            lines += [
                f"- {set_name}: {s['n_notes']} test notes, {d0['n_pred']} D0 codes, Invalid Code "
                f"Rate {num(d0['invalid'])}, notes with no D0 code {s['no_code_D0']}",
                f"- {set_name}: of {s['invalid_D0']} invalid D0 codes, {s['invalid_D0_headers']} "
                "are category headers (real but not billable)",
            ]
            if f4["invalid"]:
                lines.append(
                    f"- {set_name}: D4 gained {f4['gained']} correct and {f4['unsupported']} "
                    f"unsupported codes for {f4['invalid']} invalid ones "
                    f"({num(f4['gained'] / f4['invalid'])} and "
                    f"{num(f4['unsupported'] / f4['invalid'])} per invalid code)")
        if "verdict" in e:
            lines.append(f"- Verdict (Table VII): {e['verdict']}")
    text = "\n".join(lines) + "\n"
    write_text(out / "reports" / "paper_numbers.md", text)
    return text
