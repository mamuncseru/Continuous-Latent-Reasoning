"""Deterministic stand-ins for the two real datasets.

These exist so the test suite and the offline demo never touch the network,
and so a tiny randomly-initialised model can actually *learn* the task in
seconds on CPU — which is what makes an end-to-end pipeline test meaningful
rather than just a shape check.

Each mirrors the structure of its real counterpart:

* :func:`synthetic_arithmetic` — chained small-integer arithmetic in GSM8k-Aug's
  `<<a+b=c>>` notation, where every step feeds the next.
* :func:`synthetic_graph` — ProsQA's shape in miniature: a multi-hop chain
  through invented concepts, distractor branches, and a two-way final choice.
"""

from __future__ import annotations

import random

from .schema import ReasoningExample

_NAMES = ("alex", "tom", "davis", "sally", "fae", "rex", "mira", "juno")
_STEMS = (
    "wumpus", "yimpus", "rempus", "zorpus", "brimpus", "lempus", "gerpus",
    "timpus", "scrompus", "florpus", "quimpus", "narpus", "vompus", "dulpus",
)


def synthetic_arithmetic(
    n: int, *, seed: int = 0, min_steps: int = 2, max_steps: int = 4
) -> list[ReasoningExample]:
    """Chained arithmetic: each step consumes the previous step's result."""
    rng = random.Random(seed)
    examples: list[ReasoningExample] = []
    for i in range(n):
        n_steps = rng.randint(min_steps, max_steps)
        start = rng.randint(1, 9)
        operands = [rng.randint(1, 9) for _ in range(n_steps)]
        ops = [rng.choice("+-") for _ in range(n_steps)]

        value = start
        steps = []
        for op, operand in zip(ops, operands):
            nxt = value + operand if op == "+" else value - operand
            steps.append(f"<<{value}{op}{operand}={nxt}>>")
            value = nxt

        clauses = " ".join(
            f"then {'add' if op == '+' else 'subtract'} {operand}"
            for op, operand in zip(ops, operands)
        )
        question = f"Start with {start} , {clauses} . What is the result ?"
        examples.append(
            ReasoningExample(
                example_id=f"syn-arith-{seed}-{i}",
                question=question,
                steps=tuple(steps),
                answer=str(value),
                meta={"dataset": "synthetic_arithmetic", "n_steps": n_steps},
            )
        )
    return examples


def synthetic_graph(
    n: int,
    *,
    seed: int = 0,
    hops: tuple[int, int] = (3, 4),
    distractor_branches: int = 2,
) -> list[ReasoningExample]:
    """ProsQA in miniature: hop along a chain of `Every X is a Y` rules.

    Distractor branches hang off the true path, so the model has to *search*
    rather than follow the only available edge — the property that makes the
    real ProsQA reward latent reasoning.
    """
    rng = random.Random(seed)
    examples: list[ReasoningExample] = []
    for i in range(n):
        n_hops = rng.randint(*hops)
        # Distinct concept names per example keeps every question self-contained.
        pool = rng.sample(_STEMS, k=min(len(_STEMS), n_hops + distractor_branches + 2))
        name = rng.choice(_NAMES).capitalize()
        chain = pool[: n_hops + 1]

        steps = [f"{name} is a {chain[0]}."]
        rules = [f"{name} is a {chain[0]}."]
        for a, b in zip(chain, chain[1:]):
            rule = f"Every {a} is a {b}."
            steps.append(rule)
            rules.append(rule)

        # Distractors: extra edges off nodes on the true path, leading nowhere.
        spare = pool[n_hops + 1 :]
        for j, other in enumerate(spare[:distractor_branches]):
            anchor = chain[rng.randrange(len(chain) - 1)]
            rules.append(f"Every {anchor} is a {other}.")
        decoy = spare[distractor_branches] if len(spare) > distractor_branches else "dulpus"

        rng.shuffle(rules)
        target = chain[-1]
        options = [target, decoy]
        rng.shuffle(options)
        question = (
            " ".join(rules) + f" Is {name} a {options[0]} or {options[1]}?"
        )
        examples.append(
            ReasoningExample(
                example_id=f"syn-graph-{seed}-{i}",
                question=question,
                steps=tuple(steps),
                answer=f"{name} is a {target}.",
                meta={
                    "dataset": "synthetic_graph",
                    "n_steps": len(steps),
                    "target": target,
                    "neg_target": decoy,
                },
            )
        )
    return examples
