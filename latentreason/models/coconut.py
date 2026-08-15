"""The continuous-latent forward pass.

## What actually happens

In language mode a transformer LM does

    token -> embedding -> ... -> hidden state -> logits -> argmax -> next token

In latent mode we cut out the tail of that loop. The last hidden state `h_t`
*is* the next input embedding:

    ... -> h_t ──────────────────────────────┐
                                             ↓
                          (position t+1's input embedding)

No sampling, no argmax, no embedding-table lookup. The reasoning state never
collapses onto a vocabulary entry, so it can stay a superposition of several
candidate continuations — which is the entire point, and the reason ProsQA-like
search problems behave differently from arithmetic.

## Why this costs K+1 passes

`h_t` is only known *after* the pass that produced it, so the K latent slots
cannot be computed in parallel the way ordinary tokens can. We therefore walk
the latent region one column at a time, reusing the KV cache so nothing before
the current column is recomputed:

    pass 0      columns [0, S)          the question, in bulk
    pass 1..M   column  S+j-1           one latent slot each
    pass M+1    columns [S+M, T)        <eot>, remaining CoT, answer, in bulk

Gradients are never detached, so the answer loss back-propagates through the
whole chain of latent slots to the question. That is the only training signal
the thoughts ever get.

## Column-at-a-time, not tensor-rebuild

Because passes after the first feed exactly one column, we only ever build a
`(B, 1, H)` vector — `where(is_latent, fed_back_hidden, ordinary_embedding)` —
instead of splicing and re-stacking the whole `(B, T, H)` embedding tensor each
pass. Two consequences worth having:

* Correctness does not depend on every example's latent run starting at the
  same column. The vector fed into column `c` needs `h_{c-1}`, and stepping one
  column at a time means the previous pass produced exactly that, for every row
  at once. Alignment then becomes a pure *speed* optimisation (fewer passes),
  not a correctness requirement.
* The `pause` arm is the same code with the `where` always choosing the
  ordinary embedding — so it collapses to a single bulk pass, which is exactly
  the real computational difference between filler tokens and continuous
  thoughts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.collate import LatentBatch
from ..data.encoding import IGNORE_INDEX


def _find_trunk_attr(base_model: nn.Module) -> str:
    """Name of the attribute holding the decoder stack, minus the LM head.

    We need the trunk rather than the full causal LM because the latent loop
    works in hidden space and applies the head once, at the end. `get_decoder()`
    is the official route but is unreliable — `GPT2LMHeadModel` inherits the
    default, which returns the *whole model* — so check the conventional
    attribute names first and only fall back to it.
    """
    for name in ("model", "transformer", "gpt_neox", "decoder"):
        trunk = getattr(base_model, name, None)
        if isinstance(trunk, nn.Module):
            return name
    if base_model.get_decoder() is not base_model:
        return "__get_decoder__"
    raise TypeError(
        f"cannot locate the decoder trunk of {type(base_model).__name__}; "
        "the latent loop needs hidden states without the LM head"
    )


@dataclass
class LatentOutput:
    """Result of a latent-aware forward pass.

    `logits` is `None` unless explicitly requested: materialising `(B, T, V)`
    is the single most expensive thing this model can do, and training never
    needs it.
    """

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None  # (B, T, V), only if return_logits
    hidden: torch.Tensor | None = None  # (B, T, H)
    n_forward_passes: int = 1
    n_latent_passes: int = 0
    past_key_values: Any | None = None
    last_hidden: torch.Tensor | None = None  # (B, H) at the final column


class CoconutLM(nn.Module):
    """Wraps any causal HF LM with a continuous-latent reasoning phase.

    The wrapper owns *only* the latent loop; the base model is untouched and
    keeps all its parameters, so a trained checkpoint is a plain causal LM plus
    four extra embedding rows.
    """

    def __init__(
        self,
        base_model: nn.Module,
        *,
        arm: str = "coconut",
        detach_feedback: bool = False,
        feedback_transform: str = "identity",
    ):
        super().__init__()
        if arm not in ("coconut", "pause", "cot", "nocot"):
            raise ValueError(f"unknown arm {arm!r}")
        if feedback_transform not in ("identity", "rescale", "linear"):
            raise ValueError(f"unknown feedback_transform {feedback_transform!r}")
        self.base = base_model
        self.arm = arm
        # Ablation: cut the graph between consecutive latent slots. The forward
        # arithmetic is untouched, so the thoughts still *are* the hidden
        # states -- but no gradient crosses a slot, which turns training into
        # something much weaker than backprop-through-time. Measuring the gap
        # is how we tell whether BPTT is doing the work.
        self.detach_feedback = detach_feedback
        # Stored as a *name*, not the module: assigning a submodule here would
        # register the trunk a second time under this wrapper.
        self._trunk_attr = _find_trunk_attr(base_model)

        # A hidden state and an input embedding live on very different scales.
        # Measured on GPT-2: mean row norm of the embedding table is ~3.9,
        # while a final hidden state is ~170 -- a factor of ~40. Feeding the
        # raw vector back therefore hands the model an input far outside the
        # distribution its first layer was trained on. Coconut does exactly
        # that and relies on the curriculum to adapt, so `identity` stays the
        # default; the other two options let us measure what the mismatch
        # actually costs instead of assuming.
        self.feedback_transform = feedback_transform
        with torch.no_grad():
            weight = base_model.get_input_embeddings().weight
            target = weight.float().norm(dim=-1).mean()
        self.register_buffer("embedding_norm", target.clone(), persistent=False)
        self.feedback_proj = (
            nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)
            if feedback_transform == "linear"
            else None
        )
        if self.feedback_proj is not None:
            # Start as the identity so `linear` begins where `identity` does
            # and has to *earn* any departure from it.
            with torch.no_grad():
                self.feedback_proj.weight.copy_(
                    torch.eye(self.config.hidden_size, dtype=self.feedback_proj.weight.dtype)
                )

    # -- plumbing ---------------------------------------------------------

    @property
    def uses_feedback(self) -> bool:
        """Only `coconut` replaces slot embeddings with fed-back hidden states."""
        return self.arm == "coconut"

    @property
    def config(self):
        return self.base.config

    @property
    def trunk(self) -> nn.Module:
        """The decoder stack without the LM head; returns `last_hidden_state`."""
        if self._trunk_attr == "__get_decoder__":
            return self.base.get_decoder()
        return getattr(self.base, self._trunk_attr)

    def get_input_embeddings(self) -> nn.Module:
        return self.base.get_input_embeddings()

    def resize_token_embeddings(self, n: int):
        return self.base.resize_token_embeddings(n)

    def gradient_checkpointing_enable(self, **kwargs):
        return self.base.gradient_checkpointing_enable(**kwargs)

    # -- the latent loop --------------------------------------------------

    def forward(
        self,
        batch: LatentBatch,
        *,
        compute_loss: bool = True,
        return_logits: bool = False,
        return_cache: bool = False,
    ) -> LatentOutput:
        """Run the latent phase and score the sequence.

        The whole pass is carried out in *hidden* space — the LM head is
        applied at the end, and only to the columns that some label actually
        needs. That matters more than it sounds: at the final curriculum stage
        the supervised region is about five tokens ("### 360<eos>"), while the
        loop makes K+1 passes. Projecting every pass to a 50k-way vocabulary
        and keeping all of it alive for backprop costs tens of gigabytes and
        buys nothing.
        """
        decoder = self.trunk
        head = self.base.get_output_embeddings()
        embed = self.base.get_input_embeddings()
        input_ids = batch.input_ids
        seq_len = input_ids.size(1)

        hidden_chunks: list[torch.Tensor] = []
        cache = None
        n_passes = 0

        span = self._latent_span(batch)
        start, end = span if span is not None else (seq_len, seq_len)

        # --- pass 0: everything before the latent region, in bulk ---------
        if start > 0:
            out = decoder(
                inputs_embeds=embed(input_ids[:, :start]),
                attention_mask=batch.attention_mask[:, :start],
                position_ids=batch.position_ids[:, :start],
                use_cache=span is not None or return_cache,
            )
            hidden_chunks.append(out.last_hidden_state)
            cache = out.past_key_values
            prev_hidden = out.last_hidden_state[:, -1, :]  # (B, H) at column start-1
            n_passes += 1
        else:
            # Degenerate but legal: a latent slot at column 0 has no preceding
            # hidden state, so it keeps its placeholder embedding.
            prev_hidden = torch.zeros(
                input_ids.size(0), self.config.hidden_size, device=input_ids.device
            )

        # --- passes 1..M: one latent column at a time ---------------------
        for column in range(start, end):
            token_embed = embed(input_ids[:, column])  # (B, H)
            if start > 0:
                is_latent = self._is_latent_at(batch, column)  # (B,)
                thought = prev_hidden.detach() if self.detach_feedback else prev_hidden
                thought = self._transform_thought(thought)
                feed = torch.where(is_latent.unsqueeze(-1), thought, token_embed)
            else:
                feed = token_embed

            out = decoder(
                inputs_embeds=feed.unsqueeze(1),
                attention_mask=batch.attention_mask[:, : column + 1],
                position_ids=batch.position_ids[:, column : column + 1],
                past_key_values=cache,
                use_cache=True,
            )
            hidden_chunks.append(out.last_hidden_state)
            cache = out.past_key_values
            prev_hidden = out.last_hidden_state[:, -1, :]
            n_passes += 1

        # --- final pass: the rest of the sequence, in bulk ----------------
        if end < seq_len:
            out = decoder(
                inputs_embeds=embed(input_ids[:, end:]),
                attention_mask=batch.attention_mask,
                position_ids=batch.position_ids[:, end:],
                past_key_values=cache,
                use_cache=return_cache,
            )
            hidden_chunks.append(out.last_hidden_state)
            cache = out.past_key_values
            prev_hidden = out.last_hidden_state[:, -1, :]
            n_passes += 1

        hidden = torch.cat(hidden_chunks, dim=1)  # (B, T, H)
        return LatentOutput(
            logits=head(hidden) if return_logits else None,
            loss=self._loss(head, hidden, batch.labels) if compute_loss else None,
            hidden=hidden,
            n_forward_passes=n_passes,
            n_latent_passes=int(end - start) if span is not None else 0,
            past_key_values=cache if return_cache else None,
            last_hidden=prev_hidden,
        )

    # -- helpers ----------------------------------------------------------

    def _transform_thought(self, thought: torch.Tensor) -> torch.Tensor:
        """Map a hidden state into the space the input embeddings occupy."""
        if self.feedback_transform == "identity":
            return thought
        if self.feedback_transform == "rescale":
            norm = thought.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return thought / norm * self.embedding_norm
        return self.feedback_proj(thought)

    def _latent_span(self, batch: LatentBatch) -> tuple[int, int] | None:
        """Half-open column range that must be walked one position at a time.

        `[min latent_start, max latent_end)`. When every example's run starts at
        the same column this is exactly `max_n_latent` wide; when they differ it
        widens, which costs passes but stays correct — the extra columns simply
        carry ordinary tokens through the slow path.
        """
        if not self.uses_feedback:
            return None
        has_latent = batch.n_latent > 0
        if not bool(has_latent.any()):
            return None
        starts = batch.latent_start[has_latent]
        ends = starts + batch.n_latent[has_latent]
        return int(starts.min().item()), int(ends.max().item())

    @staticmethod
    def _is_latent_at(batch: LatentBatch, column: int) -> torch.Tensor:
        """(B,) bool — is `column` a latent slot for each example?

        Rows with no latents carry `latent_start == -1` and `n_latent == 0`, so
        the range test is false for them without a special case.
        """
        offset = column - batch.latent_start
        return (batch.latent_start >= 0) & (offset >= 0) & (offset < batch.n_latent)

    @staticmethod
    def _loss(head, hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Next-token cross entropy, projecting only the columns that need it.

        Column `i`'s hidden state predicts label `i+1`, so the head is applied
        from the first column any row supervises onward — everything earlier is
        question, `<bot>`, latent slots and `<eot>`, none of which have targets.
        """
        supervised = labels != IGNORE_INDEX
        needed = supervised[:, 1:].any(dim=0)  # (T-1,) does column i predict anything?
        if not bool(needed.any()):
            return hidden.sum() * 0.0  # keeps the graph connected, contributes nothing

        first = int(needed.nonzero()[0].item())
        logits = head(hidden[:, first:-1, :])
        targets = labels[:, first + 1 :]
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=IGNORE_INDEX,
        )
