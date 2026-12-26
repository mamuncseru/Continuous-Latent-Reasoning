"""Batching encoded examples into tensors.

Latent slots are always a contiguous run, so a batch describes them with just
`latent_start` and `n_latent` per example. That is deliberate: the forward pass
needs to address "slot *j* of example *b*" on every one of its K+1 passes, and
`latent_start[b] + j` is far cheaper and less error-prone than searching a mask
each time.

Examples in a batch may hold *different* numbers of latent slots (their step
counts differ). The batch therefore reports `max_n_latent`, and the model runs
that many feedback passes, skipping examples that have already run out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .encoding import IGNORE_INDEX, EncodedExample


@dataclass
class LatentBatch:
    input_ids: torch.Tensor  # (B, T) long
    attention_mask: torch.Tensor  # (B, T) long
    labels: torch.Tensor  # (B, T) long, IGNORE_INDEX where unsupervised
    position_ids: torch.Tensor  # (B, T) long
    latent_start: torch.Tensor  # (B,) long, -1 when the example has no latents
    n_latent: torch.Tensor  # (B,) long
    example_ids: tuple[str, ...] = ()
    answers: tuple[str, ...] = ()

    @property
    def batch_size(self) -> int:
        return self.input_ids.size(0)

    @property
    def seq_len(self) -> int:
        return self.input_ids.size(1)

    @property
    def max_n_latent(self) -> int:
        return int(self.n_latent.max().item()) if self.n_latent.numel() else 0

    def latent_mask(self) -> torch.Tensor:
        """(B, T) bool — True exactly on latent slots. Handy for assertions."""
        arange = torch.arange(self.seq_len, device=self.input_ids.device)
        offset = arange.unsqueeze(0) - self.latent_start.unsqueeze(1)
        return (self.latent_start.unsqueeze(1) >= 0) & (offset >= 0) & (
            offset < self.n_latent.unsqueeze(1)
        )

    def to(self, device) -> "LatentBatch":
        return LatentBatch(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            labels=self.labels.to(device),
            position_ids=self.position_ids.to(device),
            latent_start=self.latent_start.to(device),
            n_latent=self.n_latent.to(device),
            example_ids=self.example_ids,
            answers=self.answers,
        )


def collate(
    examples: Sequence[EncodedExample],
    pad_token_id: int,
    *,
    padding_side: str = "right",
    align_latents: bool = False,
) -> LatentBatch:
    """Pad a list of encoded examples into a :class:`LatentBatch`.

    `padding_side="left"` is for batched generation, where every sequence must
    end at the same column so one decode step advances them all together.
    Position ids are built from the attention mask rather than assumed to be
    `0..T-1`, so left-padded rows still see contiguous positions starting at 0.

    `align_latents` left-pads each row just enough that every latent run starts
    at the *same* column. This is purely an optimisation — the model is correct
    either way — but a large one: the latent loop walks one column at a time
    from the earliest latent start to the last latent end, so unaligned runs
    make it pay a pass for every question-length difference in the batch. On
    real GSM8k batches that is the difference between 7 passes and 67.

    It is not combinable with left padding: aligning the starts and aligning
    the ends are the same constraint only when every row has an equal number of
    latent slots, which is exactly the case where left padding already aligns
    them for free.
    """
    if padding_side not in ("left", "right"):
        raise ValueError(f"padding_side must be left or right, got {padding_side!r}")
    if not examples:
        raise ValueError("cannot collate an empty batch")
    if align_latents and padding_side == "left":
        raise ValueError("align_latents is incompatible with padding_side='left'")

    batch = len(examples)

    left_pad = [0] * batch
    if align_latents:
        starts = [e.latent_positions[0] for e in examples if e.latent_positions]
        if starts:
            latest = max(starts)
            left_pad = [
                latest - e.latent_positions[0] if e.latent_positions else 0
                for e in examples
            ]

    width = max(len(e) + left_pad[i] for i, e in enumerate(examples))

    input_ids = torch.full((batch, width), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch, width), dtype=torch.long)
    labels = torch.full((batch, width), IGNORE_INDEX, dtype=torch.long)
    latent_start = torch.full((batch,), -1, dtype=torch.long)
    n_latent = torch.zeros((batch,), dtype=torch.long)

    for i, example in enumerate(examples):
        length = len(example)
        offset = width - length if padding_side == "left" else left_pad[i]
        span = slice(offset, offset + length)
        input_ids[i, span] = torch.tensor(example.input_ids, dtype=torch.long)
        attention_mask[i, span] = 1
        labels[i, span] = torch.tensor(example.labels, dtype=torch.long)
        if example.latent_positions:
            positions = example.latent_positions
            if positions != list(range(positions[0], positions[0] + len(positions))):
                raise ValueError(
                    f"latent positions must be contiguous, got {positions!r}"
                )
            latent_start[i] = positions[0] + offset
            n_latent[i] = len(positions)

    # cumsum-1 clamped at 0: real tokens get 0,1,2,..., pads collapse to 0 and
    # are ignored by the attention mask anyway.
    position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)

    return LatentBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        position_ids=position_ids,
        latent_start=latent_start,
        n_latent=n_latent,
        example_ids=tuple(e.example_id for e in examples),
        answers=tuple(e.answer for e in examples),
    )
