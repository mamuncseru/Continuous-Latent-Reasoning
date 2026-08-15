"""Scoring: accuracy, tokens emitted, and the compute each arm actually spent.

Answer matching is deliberately generous about *form* and strict about
*content*. A model that writes "360." or " 360" has got the arithmetic right
and should not be marked down for punctuation; a model that writes "36" has
not. Being sloppy in the other direction would be worse — a loose match would
flatter the arms that emit more text, since more text means more chances to
contain the gold string by accident.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Sequence

import torch

from .config import ANSWER_MARKER, ExperimentConfig
from .curriculum import eval_spec
from .data import SpecialIds, assemble, collate, pre_encode
from .data.schema import ReasoningExample
from .generate import Generation, timed_generate

_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_prediction(text: str) -> str:
    """Everything after the final answer marker."""
    if ANSWER_MARKER in text:
        text = text.rsplit(ANSWER_MARKER, 1)[-1]
    return text.strip()


def normalise_number(text: str) -> str | None:
    """First number in `text`, canonicalised so 1,000 == 1000 == 1000.0."""
    match = _NUMBER_RE.search(text.replace("$", ""))
    if not match:
        return None
    raw = match.group().replace(",", "").rstrip(".")
    try:
        value = float(raw)
    except ValueError:
        return None
    return str(int(value)) if value == int(value) else str(value)


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().rstrip(".")).lower()


def is_correct(prediction: str, gold: str, dataset: str) -> bool:
    prediction = extract_prediction(prediction)
    if dataset == "gsm8k":
        predicted = normalise_number(prediction)
        return predicted is not None and predicted == normalise_number(gold)
    return normalise_text(prediction) == normalise_text(gold)


@dataclass
class EvalReport:
    """Headline numbers for one arm on one dataset."""

    n: int = 0
    accuracy: float = 0.0
    mean_tokens_emitted: float = 0.0
    mean_latent_steps: float = 0.0
    mean_forward_passes: float = 0.0
    seconds_per_example: float = 0.0
    truncated_fraction: float = 0.0
    # ProsQA only: picked the distractor rather than producing nonsense.
    wrong_branch_fraction: float | None = None
    generations: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        payload = asdict(self)
        payload.pop("generations")
        return payload


def _wrong_branch(generation: Generation, meta: dict) -> bool:
    """Did the model answer with the *other* offered target?"""
    symbols = meta.get("idx_to_symbol")
    neg = meta.get("neg_target")
    if symbols is None or neg is None:
        return False
    return symbols[neg] in extract_prediction(generation.text)


@torch.no_grad()
def evaluate(
    cfg: ExperimentConfig,
    model,
    tokenizer,
    examples: Sequence[ReasoningExample],
    *,
    stage: int | None = None,
    device: str = "cuda",
    keep_generations: bool = True,
) -> EvalReport:
    """Generate for every example and score it."""
    ids = SpecialIds.from_tokenizer(tokenizer)
    spec = eval_spec(cfg, stage)
    dataset = cfg.data.name
    meta_by_id = {e.example_id: e.meta for e in examples}

    correct = tokens = latents = passes = truncated = 0
    wrong_branch = 0
    elapsed = 0.0
    kept: list[dict] = []

    size = cfg.eval.batch_size
    for start in range(0, len(examples), size):
        chunk = examples[start : start + size]
        encoded = [
            assemble(pre_encode(e, tokenizer), spec, ids, prompt_only=True)
            for e in chunk
        ]
        batch = collate(encoded, ids.pad, padding_side="left").to(device)
        generations, seconds = timed_generate(
            model, batch, tokenizer, max_new_tokens=cfg.eval.max_new_tokens
        )
        elapsed += seconds

        for generation in generations:
            hit = is_correct(generation.text, generation.gold, dataset)
            correct += hit
            tokens += generation.tokens_emitted
            latents += generation.latent_steps
            passes += generation.forward_passes
            truncated += generation.hit_token_limit
            meta = meta_by_id.get(generation.example_id, {})
            if dataset == "prosqa" and not hit:
                wrong_branch += _wrong_branch(generation, meta)
            if keep_generations:
                kept.append(
                    {
                        "example_id": generation.example_id,
                        "prediction": extract_prediction(generation.text),
                        "raw": generation.text,
                        "gold": generation.gold,
                        "correct": bool(hit),
                        "tokens_emitted": generation.tokens_emitted,
                        "latent_steps": generation.latent_steps,
                    }
                )

    n = max(1, len(examples))
    return EvalReport(
        n=len(examples),
        accuracy=correct / n,
        mean_tokens_emitted=tokens / n,
        mean_latent_steps=latents / n,
        mean_forward_passes=passes / n,
        seconds_per_example=elapsed / n,
        truncated_fraction=truncated / n,
        wrong_branch_fraction=(wrong_branch / n) if dataset == "prosqa" else None,
        generations=kept,
    )
