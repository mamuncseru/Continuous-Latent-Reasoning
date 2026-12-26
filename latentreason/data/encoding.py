"""Turning a :class:`ReasoningExample` into the mixed token/latent sequence.

The layout, at curriculum stage `k` with `c` thoughts per replaced step:

    {question} <bot> [slot] x (k*c) <eot> {steps k+1..n} ### {answer} <eos>
    └──── masked ─────────────────────┘  └──────── supervised ────────┘

Two things are worth stating plainly, because everything downstream depends
on them:

**The latent slots are ordinary positions.** They hold a placeholder token id
so lengths, attention masks and position ids need no special handling; only
the *embedding* at those positions is swapped out at forward time. This is
what lets the `coconut` and `pause` arms share one code path — same slots,
different answer to "where does the vector come from".

**Loss never covers the latent region.** Continuous thoughts have no target to
predict; they are trained only by the gradient arriving from the supervised
tokens after `<eot>`. `<eot>` itself is masked too: `K` is fixed by the
schedule, so the model is never asked to decide when to stop thinking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from ..config import (
    ANSWER_MARKER,
    BOT_TOKEN,
    EOT_TOKEN,
    LATENT_TOKEN,
    PAUSE_TOKEN,
    SPECIAL_TOKENS,
)
from .schema import ReasoningExample

IGNORE_INDEX = -100


def prepare_tokenizer(tokenizer):
    """Add our special tokens and make sure padding exists.

    Returns the tokenizer; call `model.resize_token_embeddings(len(tokenizer))`
    afterwards. GPT-2 ships without a pad token, so we reuse EOS for padding
    and rely on the attention mask.
    """
    tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@dataclass(frozen=True)
class CurriculumSpec:
    """Everything the encoder needs to know about *how* to lay out an example.

    Kept separate from :class:`ExperimentConfig` so the encoder can be tested
    without constructing a whole experiment.
    """

    arm: str = "coconut"
    stage: int = 0
    thoughts_per_step: int = 2
    max_stage: int = 6
    # Coconut's `pad_latent_to_max`: at the final stage give every example the
    # same number of thoughts, rather than one per its own step count. Keeps
    # the compute budget uniform and stops short problems from being handed a
    # shorter think.
    pad_latent_to_max: bool = False
    # At inference the step count is unknown -- that is the whole problem being
    # solved -- so the latent budget must be fixed by the schedule alone and
    # must not consult `n_steps`.
    inference: bool = False
    max_length: int = 512

    @property
    def is_final_stage(self) -> bool:
        return self.stage >= self.max_stage

    def n_replaced_steps(self, n_steps: int) -> int:
        """How many leading CoT steps become latent for an example this size."""
        if self.arm in ("cot", "nocot"):
            return 0
        return min(self.stage, n_steps)

    def n_latent(self, n_steps: int) -> int:
        """How many latent slots this example gets."""
        if self.arm not in ("coconut", "pause"):
            return 0
        if self.inference:
            return min(self.stage, self.max_stage) * self.thoughts_per_step
        if self.pad_latent_to_max and self.is_final_stage:
            return self.max_stage * self.thoughts_per_step
        return self.n_replaced_steps(n_steps) * self.thoughts_per_step


@dataclass
class EncodedExample:
    """One training row: ids, loss mask, and where the latent slots live."""

    input_ids: list[int]
    labels: list[int]
    latent_positions: list[int]
    example_id: str = ""
    n_latent: int = 0
    answer: str = ""
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.input_ids)


@dataclass(frozen=True)
class SpecialIds:
    """The handful of token ids the layout needs, resolved once."""

    bot: int
    eot: int
    latent: int
    pause: int
    eos: int
    pad: int

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "SpecialIds":
        to_id = tokenizer.convert_tokens_to_ids
        return cls(
            bot=to_id(BOT_TOKEN),
            eot=to_id(EOT_TOKEN),
            latent=to_id(LATENT_TOKEN),
            pause=to_id(PAUSE_TOKEN),
            eos=tokenizer.eos_token_id,
            pad=tokenizer.pad_token_id,
        )

    def slot(self, arm: str) -> int:
        return self.pause if arm == "pause" else self.latent


@dataclass(frozen=True)
class PreEncoded:
    """An example tokenised once, in pieces, ready to assemble at any stage.

    The curriculum re-lays out every example seven times over a run, and the
    only thing that changes between stages is *which* pieces appear and in what
    order. Tokenising the pieces once turns each re-layout into list
    concatenation. This is only sound because GPT-2's pre-tokeniser splits on
    the space before each ` <<a*b=c>>` step, so encoding the steps separately
    gives byte-identical ids to encoding the joined chain — verified against
    both real datasets, and pinned by a test.
    """

    example_id: str
    question_ids: tuple[int, ...]
    step_ids: tuple[tuple[int, ...], ...]
    answer_ids: tuple[int, ...]
    answer: str
    meta: dict = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return len(self.step_ids)


def pre_encode(example: ReasoningExample, tokenizer) -> PreEncoded:
    """Tokenise an example's question, each CoT step, and its answer."""
    encode = lambda text: tuple(tokenizer.encode(text, add_special_tokens=False))
    return PreEncoded(
        example_id=example.example_id,
        question_ids=encode(example.question),
        step_ids=tuple(encode(" " + step) for step in example.steps),
        answer_ids=encode(f" {ANSWER_MARKER} {example.answer}")
        + (tokenizer.eos_token_id,),
        answer=example.answer,
        meta=dict(example.meta),
    )


def _visible_step_range(pre: PreEncoded, spec: CurriculumSpec) -> slice:
    """Which CoT steps are still written out as text at this stage."""
    if spec.arm == "nocot" or spec.inference:
        return slice(0, 0)
    if spec.arm == "cot":
        return slice(0, pre.n_steps)
    # coconut / pause: leading steps became latent, the rest stay text; at the
    # final stage the chain is fully internalised.
    if spec.is_final_stage:
        return slice(0, 0)
    return slice(spec.n_replaced_steps(pre.n_steps), pre.n_steps)


def assemble(
    pre: PreEncoded,
    spec: CurriculumSpec,
    ids: SpecialIds,
    *,
    prompt_only: bool = False,
) -> EncodedExample:
    """Lay out one example at one stage.

    The single implementation of the sequence format; both `encode_example` and
    `encode_prompt` route through it, so a training sequence and its matching
    inference prompt cannot drift apart.
    """
    n_latent = spec.n_latent(pre.n_steps)

    prefix: list[int] = list(pre.question_ids)
    latent_positions: list[int] = []
    if n_latent:
        prefix.append(ids.bot)
        latent_positions = list(range(len(prefix), len(prefix) + n_latent))
        prefix.extend([ids.slot(spec.arm)] * n_latent)
        prefix.append(ids.eot)

    if prompt_only:
        return EncodedExample(
            input_ids=prefix,
            labels=[IGNORE_INDEX] * len(prefix),
            latent_positions=latent_positions,
            example_id=pre.example_id,
            n_latent=n_latent,
            answer=pre.answer,
            meta=dict(pre.meta),
        )

    tail: list[int] = []
    for step in pre.step_ids[_visible_step_range(pre, spec)]:
        tail.extend(step)
    tail.extend(pre.answer_ids)

    input_ids = prefix + tail
    labels = [IGNORE_INDEX] * len(prefix) + tail

    # Truncate from the left of the *question* only, so the reasoning region
    # and the answer always survive; an over-long example would otherwise lose
    # its supervision entirely.
    if len(input_ids) > spec.max_length:
        overflow = len(input_ids) - spec.max_length
        if overflow >= len(prefix):
            raise ValueError(
                f"example {pre.example_id} cannot fit in {spec.max_length} tokens"
            )
        input_ids = input_ids[overflow:]
        labels = labels[overflow:]
        latent_positions = [p - overflow for p in latent_positions]

    return EncodedExample(
        input_ids=input_ids,
        labels=labels,
        latent_positions=latent_positions,
        example_id=pre.example_id,
        n_latent=n_latent,
        answer=pre.answer,
        meta=dict(pre.meta),
    )


def encode_example(
    example: ReasoningExample, spec: CurriculumSpec, tokenizer
) -> EncodedExample:
    """Encode for training: full sequence with a loss mask."""
    return assemble(
        pre_encode(example, tokenizer), spec, SpecialIds.from_tokenizer(tokenizer)
    )


def encode_prompt(
    example: ReasoningExample, spec: CurriculumSpec, tokenizer
) -> EncodedExample:
    """Encode for generation: everything up to and including `<eot>`.

    Decoding starts from the `<eot>` position, so whatever the arm emits next
    (remaining CoT steps for `cot`, the answer directly for the others) is
    counted as *tokens emitted*.
    """
    return assemble(
        pre_encode(example, tokenizer),
        spec,
        SpecialIds.from_tokenizer(tokenizer),
        prompt_only=True,
    )
