"""The one example type every dataset is normalised into."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ReasoningExample:
    """A question, its chain-of-thought as discrete steps, and the answer.

    The *steps* list is what makes the curriculum possible: stage `k` replaces
    the first `k` of them with continuous thoughts, so the segmentation has to
    be meaningful. For GSM8k-Aug a step is one `<<a*b=c>>` calculation; for
    ProsQA it is one edge traversal in the entailment graph.
    """

    example_id: str
    question: str
    steps: tuple[str, ...]
    answer: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    def cot_text(self) -> str:
        return " ".join(self.steps)
