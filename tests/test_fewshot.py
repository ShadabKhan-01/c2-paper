"""Version 2: few-shot prompting, and the GPU queue that runs three models on two GPUs."""

import json

from c2 import cli, kaggle
from c2.data import load_notes
from c2.generate import fingerprint, gen_path
from c2.prompts import CODING, coding_prompt, select_shots, shots_hash
from c2.utils import load_config, read_jsonl

V1, V2 = "configs/c2.yaml", "configs/c2_v2.yaml"


def test_zero_shot_config_gives_no_examples_and_the_version_1_prompt() -> None:
    cfg = load_config(V1)
    assert cli.main(["make-data"]) == 0
    assert select_shots(cfg, load_notes(cfg, "stress")) == []
    assert coding_prompt("x", []) == CODING.format(note="x")
    assert shots_hash([]) is None


def test_examples_are_five_fixed_development_notes_with_their_gold_codes() -> None:
    cfg = load_config(V2)
    assert cli.main(["make-data", "--config", V2]) == 0
    for s in ("stress", "standard"):
        notes = load_notes(cfg, s)
        shots = select_shots(cfg, notes)
        assert len(shots) == 5
        assert all(n["split"] == "dev" for n in shots)
        assert select_shots(cfg, notes) == shots                 # fixed by seed
        prompt = coding_prompt("THE NOTE", shots)
        assert prompt.startswith(CODING.split(" Note:")[0])      # same instruction as v1
        assert prompt.endswith("Note:\nTHE NOTE\nCodes:")
        for n in shots:
            assert n["text"] in prompt
            assert "\n".join(n["gold"]) in prompt


def test_fingerprint_changes_only_when_there_are_examples() -> None:
    cfg = load_config(V1)
    base = fingerprint(cfg, "qwen", "D4", "hf", "v")
    assert fingerprint(cfg, "qwen", "D4", "hf", "v", None) == base
    assert fingerprint(cfg, "qwen", "D4", "hf", "v", "abc") != base


def test_few_shot_mock_run_never_codes_an_example(tmp_path) -> None:
    out = tmp_path / "mock_v2"
    assert cli.main(["make-data", "--config", V2]) == 0
    args = ["run", "--config", V2, "--out", str(out), "--backend", "mock", "--model", "qwen",
            "--set", "stress", "--modes", "D0", "--split", "all"]
    assert cli.main(args) == 0
    ex = json.loads((out / "examples_stress.json").read_text(encoding="utf-8"))
    ids = {r["id"] for r in read_jsonl(gen_path(out, "qwen", "stress", "D0"))}
    assert len(ex["ids"]) == 5 and not set(ex["ids"]) & ids
    assert len(ids) == 300 - 5


def test_three_models_share_two_gpus(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(kaggle, "gpu_count", lambda: 2)
    kaggle.on_gpus("dev-report", ["qwen", "biomistral", "gemma"], str(tmp_path), every=0)
    out = capsys.readouterr().out
    assert out.count("Started dev-report") == 3
    assert "on GPU 1" in out
    assert all((tmp_path / "logs" / f"{m}_dev-report.log").exists()
               for m in ("qwen", "biomistral", "gemma"))


def test_nothing_starts_after_the_deadline(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(kaggle, "gpu_count", lambda: 2)
    kaggle.on_gpus("make-data", ["qwen", "gemma"], str(tmp_path), every=0, deadline=1.0)
    out = capsys.readouterr().out
    assert "Started" not in out and out.count("not started") == 2
