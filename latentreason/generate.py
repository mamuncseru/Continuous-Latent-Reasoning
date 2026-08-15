"""Latent-aware greedy decoding, with honest token accounting.

Decoding has two distinct phases and the whole point of the project is that
they cost different things:

1. **The latent phase.** `K` forward passes that emit *nothing*. The model
   thinks, and no token is produced, so none is counted.
2. **The token phase.** Ordinary autoregressive decoding starting from the
   `<eot>` position, until EOS.

`tokens_emitted` counts only phase 2, and excludes the terminating EOS — it is
the number of tokens a user would actually see. `forward_passes` counts both
phases, which is the fair compute comparison: a latent thought is not free, it
is just silent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .data.collate import LatentBatch
from .models import CoconutLM


@dataclass
class Generation:
    """What one example produced, and what it cost."""

    example_id: str
    text: str
    gold: str
    token_ids: list[int] = field(default_factory=list)
    tokens_emitted: int = 0
    latent_steps: int = 0
    forward_passes: int = 0
    hit_token_limit: bool = False


@torch.no_grad()
def generate(
    model: CoconutLM,
    batch: LatentBatch,
    tokenizer,
    *,
    max_new_tokens: int = 64,
) -> list[Generation]:
    """Run the latent phase, then greedily decode from `<eot>`.

    `batch` must be built with `padding_side="left"` so every row's prompt ends
    in the same column and one decode step advances them all. At inference K is
    fixed by the schedule, so equal-length latent runs land in the same columns
    too and the latent loop costs exactly K+1 passes.
    """
    model.eval()
    device = batch.input_ids.device
    size = batch.batch_size
    eos_id = tokenizer.eos_token_id

    prefix = model(batch, compute_loss=False, return_cache=True)
    cache = prefix.past_key_values
    hidden = prefix.last_hidden  # (B, H) — the state that predicts token 1

    head = model.base.get_output_embeddings()
    embed = model.base.get_input_embeddings()
    trunk = model.trunk

    attention = batch.attention_mask
    base_position = batch.position_ids[:, -1] + 1  # (B,)

    generated = torch.full((size, max_new_tokens), eos_id, dtype=torch.long,
                           device=device)
    lengths = torch.zeros(size, dtype=torch.long, device=device)
    active = torch.ones(size, dtype=torch.bool, device=device)
    decode_passes = 0

    for step in range(max_new_tokens):
        nxt = head(hidden).argmax(dim=-1)  # (B,)
        # A row that has already stopped keeps emitting EOS, which we never
        # count and never decode.
        nxt = torch.where(active, nxt, torch.full_like(nxt, eos_id))
        generated[:, step] = nxt
        producing = active & (nxt != eos_id)
        lengths += producing.long()
        active = producing
        if not bool(active.any()):
            break

        attention = torch.cat(
            [attention, torch.ones(size, 1, dtype=attention.dtype, device=device)],
            dim=1,
        )
        out = trunk(
            inputs_embeds=embed(nxt).unsqueeze(1),
            attention_mask=attention,
            position_ids=(base_position + step).unsqueeze(1),
            past_key_values=cache,
            use_cache=True,
        )
        hidden = out.last_hidden_state[:, -1, :]
        cache = out.past_key_values
        decode_passes += 1

    results: list[Generation] = []
    for row in range(size):
        length = int(lengths[row])
        ids = generated[row, :length].tolist()
        results.append(
            Generation(
                example_id=batch.example_ids[row] if batch.example_ids else str(row),
                text=tokenizer.decode(ids),
                gold=batch.answers[row] if batch.answers else "",
                token_ids=ids,
                tokens_emitted=length,
                latent_steps=int(batch.n_latent[row]),
                forward_passes=prefix.n_forward_passes + decode_passes,
                hit_token_limit=length >= max_new_tokens,
            )
        )
    return results


@torch.no_grad()
def timed_generate(model, batch, tokenizer, **kwargs) -> tuple[list[Generation], float]:
    """`generate`, plus wall-clock seconds for the whole batch."""
    if batch.input_ids.is_cuda:
        torch.cuda.synchronize()
    started = time.perf_counter()
    results = generate(model, batch, tokenizer, **kwargs)
    if batch.input_ids.is_cuda:
        torch.cuda.synchronize()
    return results, time.perf_counter() - started
