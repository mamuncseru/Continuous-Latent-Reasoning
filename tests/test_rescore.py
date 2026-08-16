import json

import pytest
import torch

from latentreason.config import ExperimentConfig
from latentreason.evaluate import evaluate
from latentreason.experiment import load_split, run_experiment
from latentreason.rescore import load_run


def cfg_for(tmp_path) -> ExperimentConfig:
    cfg = ExperimentConfig(run_id="rs", output_dir=str(tmp_path))
    cfg.model.arm = "coconut"
    cfg.model.thoughts_per_step = 1
    cfg.data.name = "synthetic_arithmetic"
    cfg.data.train_size = 16
    cfg.data.eval_size = 8
    cfg.data.max_length = 96
    cfg.train.max_stage = 1
    cfg.train.epochs_per_stage = 1
    cfg.train.batch_size = 8
    cfg.train.amp_dtype = None
    cfg.train.eval_every_stage = False
    cfg.eval.batch_size = 8
    cfg.eval.max_new_tokens = 8
    return cfg


@pytest.fixture
def trained(tmp_path, tokenizer):
    cfg = cfg_for(tmp_path)
    metrics = run_experiment(
        cfg, device="cpu", tiny=True, tiny_n_embd=32, save_checkpoint=True
    )
    return cfg, metrics


def test_rescoring_a_checkpoint_reproduces_the_reported_metrics(trained):
    """The claim that checkpoints make re-scoring possible, actually checked."""
    cfg, metrics = trained
    restored_cfg, tokenizer, model = load_run(cfg.run_dir)

    report = evaluate(
        restored_cfg, model, tokenizer,
        load_split(restored_cfg, restored_cfg.data.eval_split), device="cpu",
    )
    assert report.accuracy == pytest.approx(metrics["final"]["accuracy"])
    assert report.mean_tokens_emitted == pytest.approx(
        metrics["final"]["mean_tokens_emitted"]
    )
    assert report.mean_forward_passes == pytest.approx(
        metrics["final"]["mean_forward_passes"]
    )


def test_rescore_can_change_k_without_retraining(trained):
    cfg, _ = trained
    restored_cfg, tokenizer, model = load_run(cfg.run_dir)
    examples = load_split(restored_cfg, restored_cfg.data.eval_split)

    at_zero = evaluate(restored_cfg, model, tokenizer, examples, stage=0,
                       device="cpu", keep_generations=False)
    at_one = evaluate(restored_cfg, model, tokenizer, examples, stage=1,
                      device="cpu", keep_generations=False)
    assert at_zero.mean_latent_steps == 0
    assert at_one.mean_latent_steps == 1


def test_restored_config_matches_the_saved_one(trained):
    cfg, _ = trained
    restored_cfg, _, _ = load_run(cfg.run_dir)
    assert restored_cfg.model.arm == cfg.model.arm
    assert restored_cfg.train.max_stage == cfg.train.max_stage


def test_missing_checkpoint_fails_with_a_useful_message(tmp_path, tokenizer):
    cfg = cfg_for(tmp_path)
    run_experiment(cfg, device="cpu", tiny=True, tiny_n_embd=32)  # no checkpoint
    with pytest.raises(SystemExit, match="no checkpoint"):
        load_run(cfg.run_dir)
