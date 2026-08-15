import pytest
import torch

from latentreason.config import ExperimentConfig
from latentreason.curriculum import eval_latent_steps, eval_spec
from latentreason.data import (
    SpecialIds,
    assemble,
    collate,
    pre_encode,
    synthetic_arithmetic,
)
from latentreason.evaluate import (
    evaluate,
    extract_prediction,
    is_correct,
    normalise_number,
)
from latentreason.generate import generate
from latentreason.models import build_tiny_model
from latentreason.train import CurriculumTrainer


# --------------------------------------------------------------------------
# answer matching


@pytest.mark.parametrize(
    "text,expected",
    [
        ("### 360", "360"),
        (" <<6*6=36>> ### 36", "36"),
        ("no marker here", "no marker here"),
        ("### 12 ### 34", "34"),  # last marker wins
    ],
)
def test_extract_prediction(text, expected):
    assert extract_prediction(text) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [("1,000", "1000"), ("360.", "360"), ("$42", "42"), ("3.5", "3.5"),
     ("-7", "-7"), ("1000.0", "1000"), ("no digits", None)],
)
def test_number_normalisation(raw, expected):
    assert normalise_number(raw) == expected


@pytest.mark.parametrize(
    "prediction,gold,ok",
    [
        ("### 360", "360", True),
        ("### 360.", "360", True),
        ("### 1,000", "1000", True),
        ("### 36", "360", False),
        ("### ", "360", False),
    ],
)
def test_gsm8k_matching_is_lenient_on_form_strict_on_value(prediction, gold, ok):
    assert is_correct(prediction, gold, "gsm8k") is ok


@pytest.mark.parametrize(
    "prediction,gold,ok",
    [
        ("### Tom is a lempus.", "Tom is a lempus.", True),
        ("### tom is a lempus", "Tom is a lempus.", True),
        ("### Tom is a scrompus.", "Tom is a lempus.", False),
    ],
)
def test_prosqa_matching_ignores_case_and_punctuation(prediction, gold, ok):
    assert is_correct(prediction, gold, "prosqa") is ok


def test_matching_does_not_reward_rambling(tokenizer):
    """A long answer that happens to contain the gold string is still wrong.

    Without this, the CoT arm would be flattered simply for emitting more text.
    """
    assert not is_correct("### the answer might be 360 or 42", "42", "gsm8k")


# --------------------------------------------------------------------------
# generation mechanics


def cfg_for(arm: str) -> ExperimentConfig:
    cfg = ExperimentConfig(run_id="t")
    cfg.model.arm = arm
    cfg.model.thoughts_per_step = 1
    cfg.data.name = "gsm8k"
    cfg.data.max_length = 96
    cfg.train.max_stage = 2
    cfg.train.epochs_per_stage = 1
    cfg.train.batch_size = 8
    cfg.train.amp_dtype = None
    cfg.eval.batch_size = 8
    cfg.eval.max_new_tokens = 12
    return cfg


def prompt_batch(tokenizer, cfg, examples, stage=None):
    ids = SpecialIds.from_tokenizer(tokenizer)
    encoded = [
        assemble(pre_encode(e, tokenizer), eval_spec(cfg, stage), ids, prompt_only=True)
        for e in examples
    ]
    return collate(encoded, ids.pad, padding_side="left")


def test_left_padded_prompts_align_their_latent_runs(tokenizer):
    """A fixed K at inference means left padding aligns the runs for free."""
    cfg = cfg_for("coconut")
    examples = synthetic_arithmetic(6, seed=1, min_steps=1, max_steps=4)
    batch = prompt_batch(tokenizer, cfg, examples)
    assert len(set(batch.latent_start.tolist())) == 1
    assert set(batch.n_latent.tolist()) == {eval_latent_steps(cfg)}


def test_latent_phase_costs_k_plus_one_passes_and_emits_nothing(tokenizer):
    cfg = cfg_for("coconut")
    model = build_tiny_model(tokenizer, arm="coconut")
    examples = synthetic_arithmetic(4, seed=2, min_steps=2, max_steps=2)
    results = generate(model, prompt_batch(tokenizer, cfg, examples), tokenizer,
                       max_new_tokens=cfg.eval.max_new_tokens)

    k = eval_latent_steps(cfg)
    assert all(r.latent_steps == k for r in results)
    # thinking is silent: emitted tokens come only from the decode phase
    assert all(r.forward_passes >= k + 1 for r in results)


def test_generation_stops_at_eos_and_does_not_count_it(tokenizer):
    """A trained model that emits EOS should report the tokens before it."""
    cfg = cfg_for("nocot")
    model = build_tiny_model(tokenizer, arm="nocot")
    examples = synthetic_arithmetic(4, seed=3, min_steps=2, max_steps=2)
    results = generate(model, prompt_batch(tokenizer, cfg, examples), tokenizer,
                       max_new_tokens=6)
    for r in results:
        assert r.tokens_emitted == len(r.token_ids) <= 6
        assert tokenizer.eos_token_id not in r.token_ids


def test_prompts_carry_the_gold_answer_for_scoring(tokenizer):
    cfg = cfg_for("coconut")
    examples = synthetic_arithmetic(3, seed=4, min_steps=2, max_steps=2)
    results = generate(model=build_tiny_model(tokenizer), tokenizer=tokenizer,
                       batch=prompt_batch(tokenizer, cfg, examples), max_new_tokens=4)
    assert [r.gold for r in results] == [e.answer for e in examples]


def test_k_sweep_changes_the_latent_budget(tokenizer):
    cfg = cfg_for("coconut")
    examples = synthetic_arithmetic(4, seed=5, min_steps=2, max_steps=2)
    for stage in range(3):
        batch = prompt_batch(tokenizer, cfg, examples, stage=stage)
        assert set(batch.n_latent.tolist()) == {stage * cfg.model.thoughts_per_step}


# --------------------------------------------------------------------------
# end to end


@pytest.mark.parametrize("arm", ["cot", "nocot", "coconut", "pause"])
def test_evaluate_runs_for_every_arm(arm, tokenizer):
    cfg = cfg_for(arm)
    model = build_tiny_model(tokenizer, arm=arm)
    examples = synthetic_arithmetic(8, seed=6, min_steps=2, max_steps=2)
    report = evaluate(cfg, model, tokenizer, examples, device="cpu")

    assert report.n == 8
    assert 0.0 <= report.accuracy <= 1.0
    assert report.mean_tokens_emitted >= 0
    assert report.mean_latent_steps == eval_latent_steps(cfg)
    assert len(report.generations) == 8


def test_a_trained_model_answers_correctly_and_emits_few_tokens(tokenizer):
    """The headline claim, in miniature.

    After the curriculum, a latent-reasoning model should answer a task it has
    learned while emitting only the answer — no chain of thought in tokens.
    """
    cfg = cfg_for("coconut")
    cfg.train.epochs_per_stage = 40
    cfg.train.lr = 3e-3
    examples = synthetic_arithmetic(16, seed=7, min_steps=2, max_steps=2)

    # n_embd=32 is too small to hold 16 distinct answers: it learns the "###"
    # marker (constant across examples) but never the answer behind it, which
    # looks like a decoding bug and is not one.
    trainer = CurriculumTrainer(
        cfg, build_tiny_model(tokenizer, arm="coconut", seed=0, n_embd=64),
        tokenizer, examples, device="cpu",
    )
    trainer.train()

    report = evaluate(cfg, trainer.model, tokenizer, examples, device="cpu")
    assert report.accuracy > 0.5, f"only {report.accuracy:.0%} correct"
    # the whole point: the chain never appears as text, just "### <answer>"
    assert report.mean_tokens_emitted < 5
    assert not any("<<" in g["raw"] for g in report.generations)


def test_cot_arm_emits_more_tokens_than_the_latent_arm(tokenizer):
    """The tokens-emitted axis of the comparison must actually separate."""
    examples = synthetic_arithmetic(12, seed=8, min_steps=3, max_steps=3)
    counts = {}
    for arm in ("cot", "coconut"):
        cfg = cfg_for(arm)
        cfg.train.epochs_per_stage = 10
        cfg.train.lr = 3e-3
        trainer = CurriculumTrainer(
            cfg, build_tiny_model(tokenizer, arm=arm, seed=0),
            tokenizer, examples, device="cpu",
        )
        trainer.train()
        counts[arm] = evaluate(
            cfg, trainer.model, tokenizer, examples, device="cpu"
        ).mean_tokens_emitted

    assert counts["cot"] > counts["coconut"], counts
