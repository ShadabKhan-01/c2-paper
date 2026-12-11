"""Command line: make-data, tree, selfcheck, run, dev-report, analyze."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from statistics import mean

from c2 import analyze as an
from c2 import tables
from c2.backend import make_backend
from c2.codes import Vocabulary
from c2.data import load_notes, make_data
from c2.generate import GEN_MODES, check_backend_dir, gen_path, run_mode
from c2.parse import parse_codes
from c2.prompts import coding_prompt, select_shots
from c2.tree import check_tree, count_inner_ends, count_nodes
from c2.utils import SETS, load_config, read_jsonl, sha256_file, write_json

logger = logging.getLogger("c2")


def cmd_make_data(args, cfg, vocab) -> int:
    stats = make_data(cfg, vocab)
    for name in SETS:
        s = stats[name]
        print(f"{name}: {s['notes_dev']} dev + {s['notes_test']} test notes, "
              f"gold codes by length {s['gold_by_length']}")
    return 0


def cmd_tree(args, cfg, vocab) -> int:
    """Build and test one model's tree (tokenizer only, no GPU)."""
    check_backend_dir(args.out, args.backend)
    b = make_backend(args.backend, cfg, args.model, vocab.codes)
    b.load_tokenizer()
    tree = b.build_tree(vocab.codes)
    t = cfg["tree_test"]
    report = check_tree(tree, vocab.codes, b.encode, b.decode, t["n_negative"], t["seed"])
    report.update(nodes=count_nodes(tree.root), inner_ends=count_inner_ends(tree.root),
                  first_line_nodes=count_nodes(tree.first_root),
                  build_seconds=tree.build_seconds)
    write_json(args.out / f"tree_{args.model}.json", report)
    print(f"Tree {args.model}: {report['nodes']} nodes, built in {tree.build_seconds:.1f} s, "
          f"tests {'PASSED' if report['passed'] else 'FAILED'}")
    if not report["passed"]:
        print(f"  unreachable: {report['unreachable']}  accepted: {report['accepted']}")
    return 0 if report["passed"] else 1


def cmd_selfcheck(args, cfg, vocab) -> int:
    """Load the model, check determinism and validity on 3 dev notes, estimate hours."""
    check_backend_dir(args.out, args.backend)
    b = make_backend(args.backend, cfg, args.model, vocab.codes)
    b.load()
    tree = b.build_tree(vocab.codes)
    cap, beams = cfg["decoding"]["max_new_tokens"], cfg["decoding"]["num_beams"]
    stress = load_notes(cfg, "stress")
    shots = select_shots(cfg, stress, args.model)
    notes = [n for n in stress if n["split"] == "dev" and n not in shots]
    notes = [notes[0], notes[len(notes) // 2], notes[-1]]
    b.generate(coding_prompt(notes[0]["text"], shots), 8)   # warm-up, not timed
    ok = True
    secs: dict[str, list[float]] = {"D0": [], "D4": [], "D5": []}
    for n in notes:
        prompt = coding_prompt(n["text"], shots)
        d0 = b.generate(prompt, cap)
        d4 = b.generate(prompt, cap, tree=tree)
        d5 = b.generate(prompt, cap, tree=tree, num_beams=beams)
        if b.generate(prompt, cap).text != d0.text:
            ok = False
            print("FAIL: D0 is not deterministic")
        for mode, g in (("D0", d0), ("D4", d4), ("D5", d5)):
            secs[mode].append(g.seconds)
            codes = parse_codes(g.text, g.hit_cap)
            print(f"{n['id']} {mode}: {codes}  ({g.prompt_tokens} prompt + {g.gen_tokens} "
                  f"tokens, {g.seconds:.1f} s)")
            if mode != "D0" and any(c not in vocab for c in codes):
                ok = False
                print(f"FAIL: {mode} wrote a code outside V")
        print(f"{n['id']} gold: {n['gold']}")
    n_test = sum(n["split"] == "test" for s in SETS for n in load_notes(cfg, s))
    per_note = sum(mean(v) for v in secs.values()) + mean(secs["D0"])   # D3 at most one D0 call
    print(f"Estimated full run: at most {n_test * per_note / 3600:.1f} h on this GPU")
    print("SELFCHECK PASSED" if ok else "SELFCHECK FAILED")
    return 0 if ok else 1


def cmd_run(args, cfg, vocab) -> int:
    modes = args.modes.split(",")
    if set(modes) - set(GEN_MODES):
        raise SystemExit(f"--modes must be from {GEN_MODES}")
    sets = SETS if args.set == "both" else (args.set,)
    check_backend_dir(args.out, args.backend)
    for s in sets:
        load_notes(cfg, s)                 # fail before loading the model
    b = make_backend(args.backend, cfg, args.model, vocab.codes)
    b.load()
    vocab_hash = sha256_file(cfg["vocab"]["path"]) + str(cfg["vocab"]["billable_only"])
    tree = b.build_tree(vocab.codes) if {"D4", "D5"} & set(modes) else None
    write_json(args.out / f"meta_{args.model}.json", b.info())
    b.generate(coding_prompt("warm-up"), 8)               # not recorded
    deadline = time.time() + 60 * args.max_minutes if args.max_minutes else None
    for s in sets:
        for mode in sorted(modes, key=GEN_MODES.index):
            if deadline and time.time() > deadline:
                break                  # later modes (D3 needs all of D0) wait for the next run
            run_mode(b, cfg, vocab, vocab_hash, tree, args.out, args.model, s, mode,
                     args.split, args.limit, deadline)
    if deadline and time.time() > deadline:
        print(f"STOPPED AT TIME LIMIT: {args.model}. Run again to continue.")
    else:
        print(f"Done: {args.model}, sets {sets}, modes {modes}, split {args.split}")
    return 0


def cmd_dev_report(args, cfg, vocab) -> int:
    """Development notes only: what the outputs look like and how often the cap is hit."""
    for s in SETS:
        notes = {n["id"]: n for n in load_notes(cfg, s)}
        for mode in ("D0", "D4", "D5"):
            rs = [r for r in read_jsonl(gen_path(args.out, args.model, s, mode))
                  if r["split"] == "dev"]
            if not rs:
                continue
            codes = [c for r in rs for c in parse_codes(r["text"], r["hit_cap"])]
            print(f"\n{args.model} {s} {mode}: {len(rs)} dev notes, {len(codes)} codes, "
                  f"{sum(c not in vocab for c in codes)} not in V, "
                  f"{sum(r['hit_cap'] for r in rs)} hit the cap of "
                  f"{cfg['decoding']['max_new_tokens']}, most tokens used "
                  f"{max(r['gen_tokens'] for r in rs)}")
            for r in rs[:2]:
                print(f"  {r['id']} gold {notes[r['id']]['gold']} -> {r['text'][:150]!r}")
    return 0


def cmd_analyze(args, cfg, vocab) -> int:
    """Tables, figure and in-text numbers from the saved outputs (no GPU)."""
    res = an.analyze(args.out, cfg, vocab)
    for s in res["skipped"]:
        print(f"SKIPPED (not complete): {s}")
    if not res["models"]:
        raise SystemExit(f"No complete outputs in {args.out}")
    if "mock" not in args.out.name:
        for p in (args.out / "raw").glob("*.jsonl"):
            if any(r["backend"] != "hf" for r in read_jsonl(p)):
                raise SystemExit(f"Mock output found in {p}")
    for m, e in res["models"].items():
        for s in SETS:
            for mode in ("D1", "D2", "D3", "D4", "D5"):
                if s in e and e[s]["metrics"][mode]["invalid"] > 0:
                    raise SystemExit(f"{m} {s} {mode} contains a code outside V")
    stats = make_data(cfg, vocab)
    for name in tables.make_tables(args.out, cfg, res, stats):
        print(f"  {name}")
    if any("by_length" in e.get("stress", {}) for e in res["models"].values()):
        print(f"  {tables.make_figure(args.out, cfg, res).name}")
    print(tables.make_paper_numbers(args.out, cfg, res, sha256_file(cfg["vocab"]["path"])))
    print(f"Reports: {args.out / 'reports'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="c2")
    ap.add_argument("command", choices=list(COMMANDS))
    ap.add_argument("--config", default="configs/c2.yaml")
    ap.add_argument("--out", type=Path, help="run folder (/kaggle/working/c2_run02 on Kaggle)")
    ap.add_argument("--model")
    ap.add_argument("--backend", choices=("hf", "mock"), default="hf")
    ap.add_argument("--set", choices=(*SETS, "both"), default="both")
    ap.add_argument("--modes", default=",".join(GEN_MODES))
    ap.add_argument("--split", choices=("dev", "test", "all"), default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-minutes", type=float, help="stop generation cleanly after this")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    args.out = args.out or Path(cfg["out_dir"]) / cfg["run_id"]
    if args.command in ("tree", "selfcheck", "run", "dev-report") and args.model not in cfg["models"]:
        ap.error(f"--model must be one of {list(cfg['models'])}")
    return COMMANDS[args.command](args, cfg, Vocabulary.from_config(cfg))


COMMANDS = {
    "make-data": cmd_make_data, "tree": cmd_tree, "selfcheck": cmd_selfcheck, "run": cmd_run,
    "dev-report": cmd_dev_report, "analyze": cmd_analyze,
}

if __name__ == "__main__":
    sys.exit(main())
