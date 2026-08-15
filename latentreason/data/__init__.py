"""Datasets, curriculum-aware encoding, and batching."""

from .collate import LatentBatch, collate
from .encoding import (
    IGNORE_INDEX,
    CurriculumSpec,
    EncodedExample,
    encode_example,
    encode_prompt,
    prepare_tokenizer,
)
from .schema import ReasoningExample
from .sources import load_dataset, load_gsm8k_aug, load_prosqa
from .synthetic import synthetic_arithmetic, synthetic_graph

__all__ = [
    "IGNORE_INDEX",
    "CurriculumSpec",
    "EncodedExample",
    "LatentBatch",
    "ReasoningExample",
    "collate",
    "encode_example",
    "encode_prompt",
    "load_dataset",
    "load_gsm8k_aug",
    "load_prosqa",
    "prepare_tokenizer",
    "synthetic_arithmetic",
    "synthetic_graph",
]
