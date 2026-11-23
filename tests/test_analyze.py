"""Modes, labels, fate, statistics on constructed examples (fixtures, not results)."""

import numpy as np
import pytest

from c2 import analyze as an
from c2 import cli
from c2.codes import Vocabulary
from c2.generate import check_backend_dir, gen_path
from c2.utils import read_jsonl

V = Vocabulary({c: c for c in ("I10", "E11.9", "E11.8", "M10.0", "J18.9")})
ZERO = {"calls": 1, "tokens": 10, "gen_tokens": 5, "seconds": 1.0}


def note(i, gold, d0, d4, d3=None, d5=None, length=4):
    codes = an.derive_modes(d0, d3, d4, d5 or d4, V)
    return an.NoteResult(i, length, gold, codes, {m: ZERO for m in an.MODES},
                         {"D0": False, "D4": False, "D5": False})


# gold E11.9 + I10; D0 writes I10 (right), M10.0 (real, wrong), E11.98 (does not exist)
A = note("a", ["E11.9", "I10"], ["I10", "M10.0", "E11.98"], ["E11.9", "E11.8"], d3=["E11.9", "Q0X"])


def test_modes() -> None:
    assert A.codes["D1"] == ["I10", "M10.0"]
    assert A.codes["D2"] == ["I10", "M10.0", "E11.9"]
    assert A.codes["D3"] == ["I10", "M10.0", "E11.9"]
    assert A.codes["D4"] == ["E11.9", "E11.8"]


def test_metrics() -> None:
    m = an.metrics([A], "D0", V)
    assert (m["precision"], m["recall"]) == (pytest.approx(1 / 3), 0.5)
    assert m["f1"] == pytest.approx(2 * (1 / 3) * 0.5 / (1 / 3 + 0.5))
    assert m["invalid"] == m["unsupported"] == pytest.approx(1 / 3)
    assert an.metrics([A], "D1", V)["invalid"] == 0


def test_fate() -> None:
    assert an.fate([A], "D2", V) == {"invalid": 1, "gained": 1, "unsupported": 0, "lost": 0, "net": 1}
    assert an.fate([A], "D4", V) == {"invalid": 1, "gained": 1, "unsupported": 1, "lost": 1, "net": 0}


def test_near_miss_and_collateral() -> None:
    assert an.near_miss_share([A], "D4", V) == 1.0      # E11.8 shares E11 with the gold E11.9
    assert an.near_miss_share([A], "D1", V) == 0.0
    c = an.collateral([A], V)
    assert c["all_kept"] == 0 and c["correct_lost"] == 1.0


def test_holm() -> None:
    assert an.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_bootstrap_direction_and_floor() -> None:
    x = np.ones(50)
    t = an.bootstrap(lambda i: float(x[i].mean()), 50, 1000, 1, 0.95)
    assert t["lo"] == t["hi"] == 1.0 and t["p"] == 0.001
    t = an.bootstrap(lambda i: 0.0, 50, 1000, 1, 0.95)
    assert t["p"] == 1.0


@pytest.mark.parametrize("h2,h3,expected", [
    ((0.01, 0.1, 0.01), (-0.1, 0.1), "better than deletion"),
    ((0.01, 0.1, 0.01), (0.01, 0.1), "mixed"),
    ((0.01, 0.1, 0.20), (-0.1, 0.1), "no measurable gain over deletion"),
    ((-0.1, 0.1, 0.01), (-0.1, 0.1), "no measurable gain over deletion"),
    ((-0.2, -0.1, 0.01), (-0.1, 0.1), "no gain (Micro-F1 lower than deletion)"),
])
def test_verdict(h2, h3, expected) -> None:
    a = {"lo": h2[0], "hi": h2[1], "holm_p": h2[2]}
    assert an.verdict(a, {"lo": h3[0], "hi": h3[1]}, 0.05) == expected


def test_status() -> None:
    assert an.status({"lo": 0.1, "hi": 0.2, "holm_p": 0.01}, 0.05) == "supported"
    assert an.status({"lo": -0.2, "hi": -0.1, "holm_p": 0.01}, 0.05) == "contradicted"
    assert an.status({"lo": 0.1, "hi": 0.2, "holm_p": 0.05}, 0.05) == "inconclusive"
    assert an.status({"lo": -0.1, "hi": 0.2, "holm_p": 0.01}, 0.05) == "inconclusive"


def test_mock_folder_guard(tmp_path) -> None:
    with pytest.raises(ValueError):
        check_backend_dir(tmp_path / "real", "mock")
    with pytest.raises(ValueError):
        check_backend_dir(tmp_path / "mock_x", "hf")


def test_end_to_end_with_resume_and_partial_model(tmp_path, capsys) -> None:
    out = tmp_path / "mock_run"
    base = ["--out", str(out), "--backend", "mock", "--model"]
    assert cli.main(["make-data"]) == 0
    assert cli.main(["tree", *base, "llama3"]) == 0
    assert cli.main(["run", *base, "llama3", "--split", "dev", "--limit", "5"]) == 0
    assert cli.main(["dev-report", *base, "llama3"]) == 0
    assert cli.main(["run", *base, "llama3"]) == 0
    path = gen_path(out, "llama3", "stress", "D4")
    before = path.read_bytes()
    path.write_bytes(before[:-30])                         # disconnect inside the last record
    assert cli.main(["run", *base, "llama3"]) == 0
    assert sorted(r["id"] for r in read_jsonl(path)) == sorted(
        {r["id"] for r in read_jsonl(path)})
    assert len(read_jsonl(path)) == before.count(b"\n") == 215
    assert cli.main(["run", *base, "biomistral", "--split", "dev", "--limit", "2"]) == 0
    assert cli.main(["analyze", *base, "llama3"]) == 0
    text = capsys.readouterr().out
    assert "SKIPPED (not complete): biomistral/stress" in text
    assert "NOT FINAL" in (out / "reports" / "table_VII.md").read_text(encoding="utf-8")
    for name in ("II", "III_a_llama3", "III_standard_a_llama3", "IV", "V_a_llama3", "VI", "VII",
                 "VIII", "IX_llama3", "X"):
        assert (out / "reports" / f"table_{name}.csv").exists()
    assert (out / "reports" / "fig1_length.png").exists()


def test_changed_settings_are_refused(tmp_path) -> None:
    out = tmp_path / "mock_run"
    base = ["--out", str(out), "--backend", "mock", "--model", "llama3", "--set", "stress",
            "--modes", "D0", "--split", "dev", "--limit", "2"]
    cfg = tmp_path / "c.yaml"
    cfg.write_text(open("configs/c2.yaml", encoding="utf-8").read().replace(
        "max_new_tokens: 200", "max_new_tokens: 100"), encoding="utf-8")
    assert cli.main(["run", *base]) == 0
    with pytest.raises(RuntimeError, match="other settings"):
        cli.main(["run", *base, "--config", str(cfg)])
