"""Kaggle helpers and the generation time limit."""

import time

import pytest

from c2 import cli, kaggle
from c2.generate import gen_path
from c2.utils import read_jsonl


def test_restore_picks_the_largest_copy_and_keeps_existing_files(tmp_path) -> None:
    inputs = tmp_path / "input"
    for name, n in (("v1", 2), ("v2", 5)):
        raw = inputs / name / "c2_run01" / "raw"
        raw.mkdir(parents=True)
        (raw / "m_stress_D0.jsonl").write_text('{"id": 1}\n' * n, encoding="utf-8")
    run = tmp_path / "working" / "c2_run01"
    (run / "raw").mkdir(parents=True)
    (run / "raw" / "keep.jsonl").write_text("mine\n", encoding="utf-8")
    kaggle.restore(str(run), str(inputs))
    assert (run / "raw" / "m_stress_D0.jsonl").read_text(encoding="utf-8").count("\n") == 5
    assert (run / "raw" / "keep.jsonl").read_text(encoding="utf-8") == "mine\n"


def test_restore_without_input(tmp_path, capsys) -> None:
    kaggle.restore(str(tmp_path / "run"), str(tmp_path / "none"))
    assert "starting fresh" in capsys.readouterr().out


def test_no_gpu_is_refused(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(kaggle, "gpu_count", lambda: 0)
    with pytest.raises(RuntimeError, match="No GPU"):
        kaggle.on_gpus("run", ["llama3"], str(tmp_path))


def test_time_limit_stops_cleanly_and_resumes(tmp_path, capsys) -> None:
    out = tmp_path / "mock_run"
    base = ["run", "--out", str(out), "--backend", "mock", "--model", "llama3", "--set",
            "stress", "--modes", "D0"]
    assert cli.main(["make-data"]) == 0
    assert cli.main([*base, "--max-minutes", "0.000001"]) == 0
    time.sleep(0.01)
    assert "STOPPED AT TIME LIMIT" in capsys.readouterr().out
    assert len(read_jsonl(gen_path(out, "llama3", "stress", "D0"))) < 210
    assert cli.main(base) == 0
    assert len(read_jsonl(gen_path(out, "llama3", "stress", "D0"))) == 210
