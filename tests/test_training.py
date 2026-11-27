"""The judge launcher and the configs it reads. No training is started by these tests."""
import json
import subprocess
import sys

import pytest

from scripts import paper_tables
from scripts.train import train_judge


def write_config(tmp_path, output_dir):
    config = {"judges": [{
        "label": "toy_seed0", "analysed": True, "arm": "pool-matched", "backbone": "tiny", "train_seed": 0,
        "pool": "synthetic", "module": "no_such_module", "env": {"TRAIN_SEED": "0"},
        "command": "TRAIN_SEED=0 python -m no_such_module", "output_dir": str(output_dir),
    }]}
    path = tmp_path / "judges.json"
    path.write_text(json.dumps(config))
    return path


@pytest.fixture
def no_subprocess(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append(a) or pytest.fail("a training run was started"))
    return calls


def test_launcher_refuses_to_write_over_existing_weights(tmp_path, monkeypatch, no_subprocess):
    out = tmp_path / "reward_model_toy"
    out.mkdir()
    (out / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(train_judge, "CONFIGS", str(write_config(tmp_path, out)))
    monkeypatch.setattr(sys, "argv", ["train_judge", "toy_seed0"])
    with pytest.raises(SystemExit) as stop:
        train_judge.main()
    assert "already holds final weights" in str(stop.value)
    assert no_subprocess == []
    assert (out / "model.safetensors").read_bytes() == b"weights"


def test_dry_run_and_list_start_nothing(tmp_path, monkeypatch, no_subprocess, capsys):
    monkeypatch.setattr(train_judge, "CONFIGS", str(write_config(tmp_path, tmp_path / "empty")))
    monkeypatch.setattr(sys, "argv", ["train_judge", "toy_seed0", "--dry-run"])
    train_judge.main()
    assert "TRAIN_SEED=0 python -m no_such_module" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["train_judge", "--list"])
    train_judge.main()
    assert "toy_seed0" in capsys.readouterr().out
    assert no_subprocess == []


def test_unknown_judge_is_rejected(tmp_path, monkeypatch, no_subprocess):
    monkeypatch.setattr(train_judge, "CONFIGS", str(write_config(tmp_path, tmp_path / "empty")))
    monkeypatch.setattr(sys, "argv", ["train_judge", "missing"])
    with pytest.raises(SystemExit):
        train_judge.main()
    assert no_subprocess == []


def test_committed_configs_cover_the_recorded_runs(repo_root, monkeypatch):
    monkeypatch.chdir(repo_root)
    with open("configs/judges.json") as f:
        judges = json.load(f)["judges"]
    analysed = [j for j in judges if j["analysed"]]
    assert len(judges) == 38 and len(analysed) == 37
    assert len({j["label"] for j in judges}) == 38
    assert len({j["output_dir"] for j in judges}) == 38, "no two judges share an output folder"
    for j in judges:
        assert j["command"].endswith(f"python -m {j['module']}")
        assert j["env"]["TRAIN_SEED"] == str(j["train_seed"])
    assert len(paper_tables.training_runs()) == 37


def test_smoke_training_run():
    """Train a tiny model on synthetic pairs end to end. Skipped where the training libraries are absent."""
    pytest.importorskip("trl")
    from scripts.train import smoke_test

    smoke_test.main()
