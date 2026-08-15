import random

import pytest

from latentreason.config import ExperimentConfig
from latentreason.curriculum import (
    epochs_at_stage,
    eval_latent_steps,
    eval_spec,
    sample_stage,
    stage_schedule,
    total_epochs,
    train_spec,
)
from latentreason.data import ReasoningExample, encode_example, encode_prompt


def cfg_for(arm: str, **train) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.model.arm = arm
    cfg.model.thoughts_per_step = 2
    cfg.train.max_stage = 6
    for key, value in train.items():
        setattr(cfg.train, key, value)
    return cfg


def test_staged_arms_walk_every_stage_and_baselines_do_not():
    assert stage_schedule(cfg_for("coconut")) == [0, 1, 2, 3, 4, 5, 6]
    assert stage_schedule(cfg_for("pause")) == [0, 1, 2, 3, 4, 5, 6]
    assert stage_schedule(cfg_for("cot")) == [0]
    assert stage_schedule(cfg_for("nocot")) == [0]


@pytest.mark.parametrize("arm", ["cot", "nocot", "coconut", "pause"])
def test_every_arm_gets_the_same_epoch_budget(arm):
    """Otherwise the comparison measures training length, not method."""
    cfg = cfg_for(arm, epochs_per_stage=3)
    assert total_epochs(cfg) == 21
    assert sum(epochs_at_stage(cfg, s) for s in stage_schedule(cfg)) == 21


def test_pause_gets_the_identical_curriculum_to_coconut():
    """The control must differ only in where the slot vector comes from."""
    a = train_spec(cfg_for("coconut"), 3)
    b = train_spec(cfg_for("pause"), 3)
    assert a.n_latent(5) == b.n_latent(5) == 6
    assert (a.stage, a.thoughts_per_step, a.max_stage) == (
        b.stage,
        b.thoughts_per_step,
        b.max_stage,
    )


# --------------------------------------------------------------------------
# inference specs


def test_inference_latent_count_ignores_the_step_count():
    """At test time we do not know how many steps the problem needs."""
    spec = eval_spec(cfg_for("coconut"), stage=3)
    assert spec.n_latent(n_steps=1) == spec.n_latent(n_steps=99) == 6


def test_eval_defaults_to_the_fully_internalised_stage():
    assert eval_latent_steps(cfg_for("coconut")) == 12  # max_stage 6 * c 2
    assert eval_latent_steps(cfg_for("pause")) == 12
    assert eval_latent_steps(cfg_for("cot")) == 0
    assert eval_latent_steps(cfg_for("nocot")) == 0


def test_k_sweep_is_expressible_through_the_stage():
    cfg = cfg_for("coconut")
    assert [eval_latent_steps(cfg, s) for s in range(4)] == [0, 2, 4, 6]


def test_training_and_inference_agree_on_k_at_the_final_stage(tokenizer):
    """pad_latent_to_max exists to close this gap; check it actually does."""
    cfg = cfg_for("coconut", pad_latent_to_max=True)
    example = ReasoningExample("e", "q", ("<<1+1=2>>", "<<2+1=3>>"), "3")

    trained = encode_example(example, train_spec(cfg, cfg.train.max_stage), tokenizer)
    prompted = encode_prompt(example, eval_spec(cfg), tokenizer)
    assert trained.n_latent == prompted.n_latent == 12


def test_without_padding_short_problems_train_on_fewer_thoughts_than_they_get():
    """Documents the mismatch pad_latent_to_max is there to prevent."""
    cfg = cfg_for("coconut", pad_latent_to_max=False)
    assert train_spec(cfg, 6).n_latent(n_steps=2) == 4
    assert eval_spec(cfg).n_latent(n_steps=2) == 12


@pytest.mark.parametrize("arm", ["cot", "nocot", "coconut", "pause"])
def test_prompts_never_leak_the_chain_of_thought(arm, tokenizer):
    """Every arm must have to produce its own reasoning at test time."""
    cfg = cfg_for(arm)
    example = ReasoningExample("e", "Start with 3 .", ("<<3+4=7>>",), "7")
    text = tokenizer.decode(encode_prompt(example, eval_spec(cfg), tokenizer).input_ids)
    assert "<<3+4=7>>" not in text
    assert "###" not in text and "7" not in text.replace("Start with 3 .", "")


# --------------------------------------------------------------------------
# stage mixing


def test_stage_mixing_is_off_by_default():
    cfg = cfg_for("coconut", stage_mix_prob=0.0)
    rng = random.Random(0)
    assert {sample_stage(cfg, 4, rng) for _ in range(50)} == {4}


def test_stage_mixing_draws_earlier_stages_sometimes():
    cfg = cfg_for("coconut", stage_mix_prob=0.5)
    rng = random.Random(0)
    drawn = {sample_stage(cfg, 4, rng) for _ in range(200)}
    assert len(drawn) > 1 and drawn <= set(range(7))


def test_stage_mixing_never_applies_to_unstaged_arms():
    cfg = cfg_for("cot", stage_mix_prob=1.0)
    rng = random.Random(0)
    assert {sample_stage(cfg, 0, rng) for _ in range(20)} == {0}
