import json

import pytest

from latentreason.config import ARMS, DATASETS, ExperimentConfig


def test_defaults_are_coherent():
    cfg = ExperimentConfig()
    assert cfg.model.arm in ARMS
    assert cfg.data.name in DATASETS
    assert cfg.run_dir.as_posix() == "results/dev"


def test_round_trips_through_json(tmp_path):
    cfg = ExperimentConfig(run_id="r1")
    cfg.model.arm = "pause"
    cfg.train.max_stage = 6
    path = tmp_path / "config.json"
    cfg.save(path)

    loaded = ExperimentConfig.load(path)
    assert loaded == cfg
    assert json.loads(path.read_text())["model"]["arm"] == "pause"


def test_rejects_unknown_keys():
    payload = ExperimentConfig().to_dict()
    payload["train"]["lr_schedule"] = "cosine"
    with pytest.raises(ValueError, match="unknown train config keys"):
        ExperimentConfig.from_dict(payload)
