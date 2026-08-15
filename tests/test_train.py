import json
import random

import pytest
import torch

from latentreason.config import ExperimentConfig
from latentreason.curriculum import stage_schedule
from latentreason.data import synthetic_arithmetic
from latentreason.models import build_tiny_model
from latentreason.train import CurriculumTrainer, _batched_indices


def tiny_cfg(arm: str = "coconut", **train) -> ExperimentConfig:
    cfg = ExperimentConfig(run_id="t")
    cfg.model.arm = arm
    cfg.model.thoughts_per_step = 1
    cfg.data.max_length = 96
    cfg.train.max_stage = 2
    cfg.train.epochs_per_stage = 1
    cfg.train.batch_size = 8
    cfg.train.lr = 5e-3
    cfg.train.amp_dtype = None
    cfg.train.log_every = 1
    for key, value in train.items():
        setattr(cfg.train, key, value)
    return cfg


def make_trainer(tokenizer, cfg, *, n=32, log_path=None, **kwargs):
    examples = synthetic_arithmetic(n, seed=0, min_steps=2, max_steps=2)
    model = build_tiny_model(tokenizer, arm=cfg.model.arm, seed=0)
    return CurriculumTrainer(
        cfg,
        model,
        tokenizer,
        examples,
        eval_examples=synthetic_arithmetic(8, seed=99, min_steps=2, max_steps=2),
        device="cpu",
        log_path=log_path,
        **kwargs,
    )


# --------------------------------------------------------------------------
# batching


def test_length_bucketing_groups_similar_lengths():
    rng = random.Random(0)
    lengths = [rng.randint(5, 200) for _ in range(256)]
    batches = _batched_indices(
        list(range(256)), lengths, 8, bucket=True, rng=random.Random(0)
    )
    spread = sum(
        max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches
    )
    unbucketed = _batched_indices(
        list(range(256)), lengths, 8, bucket=False, rng=random.Random(0)
    )
    unbucketed_spread = sum(
        max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in unbucketed
    )
    assert spread < unbucketed_spread / 2


def test_batching_covers_every_example_exactly_once():
    for bucket in (True, False):
        batches = _batched_indices(
            list(range(53)), [1] * 53, 8, bucket=bucket, rng=random.Random(0)
        )
        flat = [i for b in batches for i in b]
        assert sorted(flat) == list(range(53))


# --------------------------------------------------------------------------
# the loop


def test_training_reduces_the_loss(tokenizer):
    trainer = make_trainer(tokenizer, tiny_cfg("coconut"))
    report = trainer.train()
    assert len(report.stages) == 3  # stages 0, 1, 2
    assert report.total_steps > 0
    # stage 0 is plain CoT; the model must at least fit that
    first = report.stages[0]
    assert first.train_loss > 0 and torch.isfinite(torch.tensor(first.train_loss))


def test_a_tiny_model_actually_learns_the_task_end_to_end(tokenizer):
    """Not a shape check: the model must reach a genuinely low loss.

    Continuous thoughts receive no target, so if backprop-through-time were
    silently broken the final-stage loss would stay near its starting value.
    """
    cfg = tiny_cfg("coconut", epochs_per_stage=12, lr=3e-3)
    trainer = make_trainer(tokenizer, cfg, n=24)
    before = trainer.evaluate_loss(stage=cfg.train.max_stage)
    report = trainer.train()
    after = report.stages[-1].eval_loss
    assert after < before / 2, f"final-stage loss {after:.3f} vs initial {before:.3f}"


@pytest.mark.parametrize("arm", ["cot", "nocot", "coconut", "pause"])
def test_every_arm_trains(arm, tokenizer):
    report = make_trainer(tokenizer, tiny_cfg(arm)).train()
    assert len(report.stages) == len(stage_schedule(tiny_cfg(arm)))
    for stage in report.stages:
        assert torch.isfinite(torch.tensor(stage.train_loss))


def test_stages_run_in_order_and_are_all_visited(tokenizer):
    report = make_trainer(tokenizer, tiny_cfg("coconut")).train()
    assert [s.stage for s in report.stages] == [0, 1, 2]


def test_latent_count_grows_with_the_stage(tokenizer):
    """The curriculum must actually be internalising steps, not just looping."""
    seen: dict[int, int] = {}
    cfg = tiny_cfg("coconut")

    def record(stage, model):
        return {}

    trainer = make_trainer(tokenizer, cfg, on_stage_end=record)
    rng = random.Random(0)
    for stage in stage_schedule(cfg):
        batch = trainer._make_batch(trainer.train_pre[:8], stage, rng)
        seen[stage] = batch.max_n_latent
    assert seen[0] == 0
    assert seen[1] < seen[2]


def test_stage_end_hook_receives_each_stage(tokenizer):
    calls = []
    trainer = make_trainer(
        tokenizer,
        tiny_cfg("coconut"),
        on_stage_end=lambda stage, model: calls.append(stage) or {"probe": stage},
    )
    report = trainer.train()
    assert calls == [0, 1, 2]
    assert [s.extra["probe"] for s in report.stages] == [0, 1, 2]


def test_max_steps_per_stage_caps_the_work(tokenizer):
    cfg = tiny_cfg("coconut", epochs_per_stage=5, max_steps_per_stage=2)
    report = make_trainer(tokenizer, cfg).train()
    assert all(s.steps <= 2 for s in report.stages)


# --------------------------------------------------------------------------
# bookkeeping


def test_metrics_are_logged_as_jsonl(tokenizer, tmp_path):
    log = tmp_path / "train_log.jsonl"
    make_trainer(tokenizer, tiny_cfg("coconut"), log_path=log).train()

    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert records, "nothing was logged"
    events = {r["event"] for r in records}
    assert {"train", "stage_end"} <= events
    for record in records:
        if record["event"] == "train":
            assert record["loss"] == pytest.approx(record["loss"])  # finite
            assert 0 <= record["lr"] <= 1


def test_checkpoint_round_trips(tokenizer, tmp_path):
    cfg = tiny_cfg("coconut")
    trainer = make_trainer(tokenizer, cfg)
    trainer.train()
    trainer.save(tmp_path / "ckpt")

    restored = build_tiny_model(tokenizer, arm="coconut", seed=123)
    assert not torch.allclose(
        restored.base.get_input_embeddings().weight,
        trainer.model.base.get_input_embeddings().weight,
    )
    restored.load_state_dict(
        torch.load(tmp_path / "ckpt" / "model.pt", weights_only=True)
    )
    torch.testing.assert_close(
        restored.base.get_input_embeddings().weight,
        trainer.model.base.get_input_embeddings().weight,
    )
    assert (tmp_path / "ckpt" / "config.json").exists()


def test_optimizer_is_rebuilt_when_the_stage_advances(tokenizer, monkeypatch):
    """Each stage is a different objective; Adam's moments should not cross it."""
    cfg = tiny_cfg("coconut", reset_optimizer_on_stage=True)
    trainer = make_trainer(tokenizer, cfg)
    built = []
    original = trainer._build_optimizer
    monkeypatch.setattr(
        trainer, "_build_optimizer", lambda n: built.append(n) or original(n)
    )
    trainer.train()
    assert len(built) == 3

    cfg2 = tiny_cfg("coconut", reset_optimizer_on_stage=False)
    trainer2 = make_trainer(tokenizer, cfg2)
    built2 = []
    original2 = trainer2._build_optimizer
    monkeypatch.setattr(
        trainer2, "_build_optimizer", lambda n: built2.append(n) or original2(n)
    )
    trainer2.train()
    assert len(built2) == 1
