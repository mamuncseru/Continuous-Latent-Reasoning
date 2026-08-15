"""Loader tests against the real files. Marked `slow`: they download ~90 MB once.

Run with `pytest -m slow`.
"""

import pytest

from latentreason.data import CurriculumSpec, encode_example, load_dataset
from latentreason.data.sources import data_dir

pytestmark = pytest.mark.slow


def _skip_unless_cached(name: str, filename: str):
    if not (data_dir() / name / filename).exists():
        pytest.skip(f"{name}/{filename} not downloaded; run the loader once first")


def test_gsm8k_aug_parses_and_every_example_has_steps():
    _skip_unless_cached("gsm8k", "train.txt")
    examples = load_dataset("gsm8k", "train", limit=2000)
    assert len(examples) == 2000
    assert all(e.n_steps > 0 for e in examples)
    assert all(e.answer for e in examples)
    # answers are numeric in GSM8k
    assert all(e.answer.replace("-", "").replace(".", "").isdigit() for e in examples)


def test_prosqa_answer_names_the_positive_target():
    _skip_unless_cached("prosqa", "valid.json")
    examples = load_dataset("prosqa", "valid")
    assert len(examples) == 300
    for e in examples:
        symbols = e.meta["idx_to_symbol"]
        target = symbols[e.meta["target"]]
        neg = symbols[e.meta["neg_target"]]
        assert target in e.answer and neg not in e.answer


def test_real_examples_fit_the_configured_window(tokenizer):
    _skip_unless_cached("gsm8k", "train.txt")
    _skip_unless_cached("prosqa", "valid.json")
    for name, limit, max_length in (("gsm8k", 2000, 256), ("prosqa", 300, 640)):
        spec = CurriculumSpec(arm="cot", stage=0, max_length=max_length)
        for example in load_dataset(name, "train" if name == "gsm8k" else "valid", limit=limit):
            assert len(encode_example(example, spec, tokenizer)) <= max_length
