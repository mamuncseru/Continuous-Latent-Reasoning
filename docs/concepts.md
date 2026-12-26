# Concepts

This page explains the four mechanisms behind the codebase: the continuous
latent loop, the four experimental arms, the multi-stage curriculum, and
honest compute accounting. For practical training advice and pitfalls, see
[Adapting a pretrained LM](adaptation-procedure.md).

---

## The continuous latent loop

An ordinary causal language model generates one discrete token per step:

```text
token → embedding → transformer → hidden state h_t → logits → argmax → token
```

Every reasoning step is forced through a ~50k-way discrete bottleneck (the
vocabulary). Coconut cuts off the tail of that pipeline and feeds the final
hidden state `h_t` directly back as the next position's input embedding:

```text
… → h_t ────────────────────┐
                            ↓
     h_t becomes position t+1's input embedding
```

No logits, no argmax, no embedding-table lookup. Because `h_t` stays continuous,
it does not have to commit to a single vocabulary entry — in principle, it can
maintain a superposition over multiple candidate paths in a search graph until
later steps disambiguate.

### Sequence layout

At curriculum stage `k` with `c` thoughts per replaced CoT step, the sequence
is laid out as:

```text
{question} <bot> [slot] × (k·c) <eot> {remaining steps} ### {answer} <eos>
└─────────── loss masked (-100) ───────────┘ └──────── supervised ────────┘
```

Four special tokens are added to the base tokenizer (`<bot>`, `<eot>`,
`<latent>`, `<pause>`). The latent slots occupy ordinary sequence positions so
lengths, attention masks, and position IDs remain standard. At forward time,
`CoconutLM` walks the latent columns one at a time, reusing the KV cache:

1. **Pass 0 (bulk):** everything before the first latent column (the question
   and `<bot>`).
2. **Passes 1..M (column-by-column):** at each column `j`, `CoconutLM` computes
   `where(is_latent, transform(h_{j-1}), embed(input_ids[:, j]))`, feeding the
   previous hidden state straight into the trunk.
3. **Final pass (bulk):** `<eot>`, any remaining text CoT steps, and the answer.

Gradients are never detached across passes (unless `--detach-feedback` is set
for ablation), so the answer cross-entropy loss back-propagates through the
entire latent chain (BPTT). The LM head is applied **once**, at the end, only
to columns that at least one row supervises — avoiding `(B, T, V)` logit
materialisation across `K+1` passes.

---

## The four arms

All four arms run through identical training, evaluation, and assembly code.
Only `latentreason/curriculum.py` and `CoconutLM.uses_feedback` know which arm
is active:

| Arm | Sequence before answer | Latent passes | Isolates |
| --- | --- | ---: | --- |
| `cot` | Full text chain-of-thought | 0 | Standard discrete reasoning |
| `nocot` | Nothing | 0 | Direct-answer floor / task priors |
| `coconut` | `<bot> [<latent>]×K <eot>` | `K` | Continuous hidden-state feedback + curriculum |
| `pause` | `<bot> [<pause>]×K <eot>` | 0 (1 bulk pass) | Extra slots + curriculum, **no** continuous feedback |

The `pause` arm is the crucial control. Its `<pause>` slots keep their own
learned static embedding rather than overwriting it with `h_{t-1}`. Comparing
`coconut` against `pause` separates "continuous hidden-state feedback" from
"extra forward compute and curriculum internalisation".

---

## The multi-stage curriculum

A continuous thought has no ground-truth target. Asking an untrained model to
jump straight from question to answer across `K` latent slots gives BPTT no
useful gradient. Coconut solves this with a staged curriculum (`0 .. max_stage`):

- **Stage 0:** full chain-of-thought in tokens (standard SFT warm start).
- **Stage `k`:** the first `k` CoT steps are replaced by `k × c` latent slots;
  remaining steps stay as supervised text.
- **Stage `S` (`max_stage`):** the entire chain is internalised; only
  `### {answer} <eos>` is supervised.

Three design choices keep the comparison fair and stable:

1. **Equalised epoch budgets.** A staged arm trains for
   `epochs_per_stage × (max_stage + 1)` total epochs. `cot` and `nocot` run at
   a single stage for that exact same total epoch count (`total_epochs()`).
2. **Train–inference K agreement (`pad_latent_to_max`).** At test time the
   model does not know how many steps a problem needs, so `K` is fixed by the
   schedule (`max_stage × thoughts_per_step`). Enabling `pad_latent_to_max`
   gives every training example that same `K` at the final stage so train and
   test distributions match.
3. **Batch alignment (`align_latents`).** Because questions differ in length,
   unaligned latent runs force `CoconutLM` to step column-by-column across the
   entire spread of start positions. Left-padding each row so all latent runs
   start at the same column cuts GSM8k batch passes from ~67 down to ~8 without
   changing the math.

---

## Honest compute accounting

Continuous thoughts emit zero tokens, but they are not free. Every evaluation
tracks two distinct costs in `latentreason/generate.py`:

- **`tokens_emitted`** — visible tokens decoded after `<eot>`, excluding the
  terminating EOS. This measures output length, context usage, and
  token-billed cost.
- **`forward_passes`** — `prefix.n_forward_passes + decode_passes`. For
  `coconut`, `K` thoughts add `K + 1` sequential passes before decoding even
  begins; for `pause`, the entire prompt and all `K` pause slots run in a
  single bulk pass.
