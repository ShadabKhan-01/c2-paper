"""Codes, parser, tree, data. CPU only; no downloads."""

import pytest

from c2.codes import Vocabulary, code_length, normalize, rule_repair
from c2.data import load_conditions, make_standard, make_stress, add_split, check_notes
from c2.parse import parse_codes
from c2.tree import END, CodeTree, check_tree, count_inner_ends, count_nodes, walk
from c2.utils import append_jsonl, load_config, read_jsonl, repair_tail

CFG = load_config("configs/c2.yaml")
VOCAB = Vocabulary.from_config(CFG)
SMALL = Vocabulary({"I10": "a", "E11.9": "b", "E11": "c", "M89.8": "d"})


def encode(texts):
    return [[ord(ch) for ch in t] for t in texts]


def decode(ids):
    return "".join(map(chr, ids))


def test_vocabulary_is_the_cdc_codes_file() -> None:
    assert len(VOCAB) == 74044
    assert "E11.9" in VOCAB and "e119" in VOCAB and "U07.1" in VOCAB
    assert "E11" not in VOCAB and "E11" in VOCAB.headers


def test_normalize_and_length() -> None:
    assert normalize(" e119 ") == "E11.9" and normalize("i10") == "I10"
    assert code_length("T22.721D") == 7


def test_rule_repair() -> None:
    assert rule_repair("M89.811", SMALL) == "M89.8"
    assert rule_repair("E11.XX", SMALL) == "E11"
    assert rule_repair("Z99.9", SMALL) is None


@pytest.mark.parametrize("text,codes", [
    ("I10\nE11.9\nI10", ["I10", "E11.9"]),
    ("1. Gout (M10.0)\n- e119 Type 2 diabetes", ["M10.0", "E11.9"]),
    ("Vitamin B12 deficiency (D51.9)", ["D51.9"]),
    ("M84.475AXX", ["M84.475AXX"]),            # over-long: kept, counted as invalid
    ("U07.1\nM1A.0110\nC7A.00", ["U07.1", "M1A.0110", "C7A.00"]),
    ("ICD10CM HbA1c T2DM", []),
])
def test_parse(text, codes) -> None:
    assert parse_codes(text) == codes


def test_parse_drops_code_cut_by_cap() -> None:
    assert parse_codes("I10\nE11.", hit_cap=True) == ["I10"]
    assert parse_codes("J18.9, E86.0, E86.", hit_cap=True) == ["J18.9", "E86.0"]
    assert parse_codes("E11.9", hit_cap=True) == []
    assert parse_codes("J18.9, E86.0, E86.1") == ["J18.9", "E86.0", "E86.1"]


def test_tree_allows_stop_and_continue_when_one_code_starts_another() -> None:
    t = CodeTree.build(SMALL.codes, encode, [0], ">")
    starts = {ord("I"), ord("E"), ord("M")}
    assert count_inner_ends(t.root) == 1                      # E11 is the start of E11.9
    assert set(t.allowed([])) == starts | {ord(" "), 0}
    assert set(t.allowed(encode(["E11"])[0])) == {ord("."), 10, 44, 0}
    assert set(t.allowed(encode(["E11.9"])[0])) == {10, 44, 0}
    assert set(t.allowed(encode(["I10\n"])[0])) == starts | {0}
    assert t.allowed([ord("I"), 0]) == [0]                    # after the end token
    assert t.allowed([ord("Q")]) == [0]                       # dead beam
    assert ord(" ") not in t.allowed(encode(["I10\n"])[0])    # no space after a line break


def test_tree_comma_separator() -> None:
    t = CodeTree.build(SMALL.codes, encode, [0], ">")
    assert set(t.allowed(encode(["I10,"])[0])) == {ord("I"), ord("E"), ord("M"), ord(" ")}
    assert 0 not in t.allowed(encode(["I10,"])[0])            # no trailing comma
    assert set(t.allowed(encode(["I10, E11.9"])[0])) == {10, 44, 0}
    assert t.allowed(encode(["I10, Q"])[0]) == [0]


def test_tree_whole_code_list() -> None:
    t = CodeTree.build(VOCAB.codes, encode, [0], ">")
    rep = check_tree(t, VOCAB.codes, encode, decode, 1000, 7)
    assert rep["passed"] and rep["codes"] == 74044 and count_nodes(t.root) > 74044
    assert END not in walk(t.root, encode(["E11"])[0])


def test_tree_check_detects_a_bad_tree() -> None:
    t = CodeTree.build(["I10"], encode, [0], ">")
    assert not check_tree(t, SMALL.codes, encode, decode, 5, 1)["passed"]


def test_stress_set_is_balanced_and_homogeneous() -> None:
    notes = add_split(make_stress(CFG, VOCAB), 0.3, 2027)
    check_notes(notes, VOCAB)
    for split, n_notes, n_codes in (("dev", 18, 36), ("test", 42, 84)):
        for length in range(3, 8):
            sub = [n for n in notes if n["length"] == length and n["split"] == split]
            assert len(sub) == n_notes and sum(len(n["gold"]) for n in sub) == n_codes
    for n in notes:
        assert all(VOCAB.desc[g] in n["text"] for g in n["gold"])
        assert not any(g in n["text"] for g in n["gold"])
    assert notes == add_split(make_stress(CFG, VOCAB), 0.3, 2027)


def test_standard_set() -> None:
    notes = make_standard(CFG, VOCAB)
    check_notes(add_split(notes, 0.3, 2027), VOCAB)
    assert len(notes) == 300 == len({n["text"] for n in notes})
    assert all(3 <= len(n["gold"]) <= 6 for n in notes)
    assert all(c["code"] in VOCAB for c in load_conditions(VOCAB))


def test_broken_last_line_is_dropped(tmp_path) -> None:
    p = tmp_path / "x.jsonl"
    append_jsonl(p, {"id": 1})
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"id": 2, "te')
    assert read_jsonl(p) == [{"id": 1}]
    repair_tail(p)
    append_jsonl(p, {"id": 3})
    assert [r["id"] for r in read_jsonl(p)] == [1, 3]


def test_gemma_computes_in_bfloat16_and_others_keep_the_shared_setting() -> None:
    from c2.backend import model_quant
    assert model_quant(CFG, "gemma")["compute_dtype"] == "bfloat16"
    assert model_quant(CFG, "biomistral") is CFG["quantisation"]
    assert CFG["quantisation"]["compute_dtype"] == "float16"
