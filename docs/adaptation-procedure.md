# Adapting a pretrained LM to reason in continuous latent space

How to take an off-the-shelf causal LM and train it to think in hidden states
instead of tokens, and the things that bite. Everything here is either
implemented in this repo or measured on it; where a number appears, it came
from a run rather than a paper.

## 0. The mechanism, precisely

An ordinary decoding step is

```
token → embedding → transformer → hidden state h_t → logits → argmax → token
```

A latent step deletes the tail of that pipeline and closes the loop early:

```
… → h_t ──────────────────┐
                          ↓
     h_t becomes position t+1's input embedding
```

`h_t` is used **as an input embedding**, unchanged. No sampling, no argmax, no
lookup in the embedding table. The consequence that matters is that the state
is never forced to commit to one vocabulary entry, so it can carry a
distribution over several continuations at once.

The sequence the model sees:

```
{question} <bot> [slot]×K <eot> {answer}
└──────── no loss ──────────────┘ └ loss ┘
```

Slots hold a placeholder token id so that lengths, attention masks and position
ids stay completely ordinary; only the *embedding* at those positions is
replaced at forward time.

## 1. Tokenizer and embedding surgery

Add four tokens — `<bot>`, `<eot>`, `<latent>`, `<pause>` — then resize the
embedding matrix. `<latent>` is a placeholder whose row is overwritten at every
slot; it exists so unfilled positions still have a defined embedding.
`<pause>`'s row, by contrast, is *used*, and learning it is the entire pause
baseline.

GPT-2 ships without a pad token; reuse EOS and rely on the attention mask.

## 2. The curriculum — and why it is not optional

A continuous thought has no target. Nothing supervises it directly; its only
gradient arrives from the answer tokens after `<eot>`, backwards through the
chain of latent passes. Ask an untrained model to bridge the entire chain at
once and there is no signal to bootstrap from.

So walk it there, one reasoning step at a time:

| Stage | What the model sees |
| --- | --- |
| 0 | full chain-of-thought, in tokens — an ordinary SFT warm start |
| k | first `k` steps replaced by `k×c` continuous thoughts; the rest still text |
| S | the whole chain internalised; only the answer is supervised |

`c` (thoughts per replaced step) is 2 for GSM8k-Aug and 1 for ProsQA here.
`S = 6` because 99% of GSM8k-Aug chains have ≤6 steps — pick it from the step
distribution of your data, not by taste.

**Reset the optimizer when the stage advances.** Each stage is a genuinely
different objective. Carrying Adam's second-moment estimates across the
discontinuity calibrates the first steps of a new stage to the previous one.

**Consider mixing stages.** `stage_mix_prob` draws a random earlier stage for a
fraction of examples. Training strictly stage-by-stage lets the model forget the
text pathway it no longer sees, and that forgetting shows up as instability when
the next stage arrives.

## 3. Make training and inference agree about K

At training time the number of thoughts can be derived from the example's own
step count. **At inference it cannot** — not knowing how many steps the problem
needs is the problem. So K at test time has to come from the schedule alone.

If you skip this, short problems train on 4 thoughts and are then handed 12 at
test time, and the model sees an input distribution it never trained on. The fix
is `pad_latent_to_max`: at the final stage, give every example the same latent
budget regardless of its own step count. Both paths in this repo route through
one `assemble()` so a training sequence and its inference prompt cannot drift.

## 4. The scale mismatch nobody mentions

Measured on GPT-2:

| Quantity | Mean L2 norm |
| --- | --- |
| input embedding row | **3.9** |
| final hidden state | **168** |

A factor of ~40. Feeding the raw hidden state back therefore hands layer 0 an
input far outside anything it saw in pretraining. Coconut does exactly this and
relies on the curriculum to absorb it, so `identity` is the default here too —
but the repo also implements `rescale` (project onto the embedding table's mean
row norm) and `linear` (a learned map, initialised to the identity so it has to
earn any departure). If your base model trains unstably in the first latent
stage, this is the first thing to look at.

## 5. Cost: K+1 sequential passes

`h_t` is only known after the pass that produced it, so latent slots **cannot be
computed in parallel** the way ordinary tokens can. K thoughts cost K+1 forward
passes, with the KV cache reused so nothing before the current column is
recomputed.

This is the honest compute story, and it is why the pause-token control is worth
running: filler tokens occupy the same slots but need no feedback, so they train
in a *single* bulk pass. Any accuracy the latent arm buys is bought with
sequential compute the pause arm does not spend.

Two implementation notes that are worth real money:

* **Align the latent runs across a batch.** The loop walks one column at a time
  from the earliest latent start to the last latent end. If runs start at
  different columns — which they do, because questions differ in length — it
  pays a pass per column of spread. On real GSM8k batches that was **67 passes
  where 8 were needed**. Left-padding rows so every run starts at the same
  column fixed it: 1.93s → 0.64s per step.
* **Stay in hidden space; apply the LM head once, at the end, only to the
  columns some label needs.** At the final stage the supervised region is about
  five tokens while the loop makes K+1 passes; projecting each pass to a 50k
  vocabulary and keeping it alive for backprop cost **32GB against 17GB** at
  batch 64, and bought nothing.

## 6. Equalise the training budget across arms

A staged arm sees `epochs_per_stage` epochs at each of `S+1` stages. If the
baselines get `epochs_per_stage` *total*, they train for a seventh as long and
lose for reasons that have nothing to do with latent reasoning. Derive the
budget from the staged schedule for every arm. (This repo got it wrong first;
a test caught it.)

## 7. Things that will waste an afternoon

- **`from_config` returns a model in training mode.** GPT-2's 0.1 dropout then
  makes two passes over the same input disagree, and every equivalence the
  latent loop relies on becomes untestable. Call `.eval()`.
- **`get_decoder()` is not reliable.** `GPT2LMHeadModel` inherits the default
  implementation, which returns the whole model, LM head included. Resolve the
  trunk by attribute name (`.model`, `.transformer`, …).
- **A tiny model that emits `### ### ###` is not necessarily a decoding bug.**
  It has learned the answer *marker* (constant across examples) and not the
  answer behind it. Teacher-forced accuracy separates the two cases: 0.62 at
  `n_embd=32` versus 1.00 at `n_embd=64`, same code.
- **Pre-tokenising CoT steps separately is safe here, but check it.** GPT-2's
  pre-tokeniser splits on the space before each ` <<a*b=c>>`, so per-step
  encoding is byte-identical to encoding the joined chain — verified over 3,300
  real examples from both datasets. A tokenizer that merges across that
  boundary would silently corrupt every stage.
- **On a SLURM cluster:** `sbatch` copies the batch script to a spool directory,
  so `BASH_SOURCE` does not point at your repo — use `SLURM_SUBMIT_DIR`. And if
  the compute nodes have no egress, pre-fetch models and datasets from the login
  node and set `HF_HUB_OFFLINE=1`.

## 8. Verifying the loop actually does what it claims

Three checks that catch nearly everything, all in `tests/test_model.py`:

1. **Against a naive reference.** Rebuild the whole embedding tensor and re-run
   a full forward pass per slot, no cache, no column bookkeeping. Causal
   attention makes that obviously correct, and the fast path must match it —
   including with ragged latent counts in one batch.
2. **Perturb the `<latent>` embedding row.** The output must not change. This is
   the sharpest available evidence that the fed-back hidden state genuinely
   *replaces* the placeholder rather than being blended with it. The mirror
   test on `<pause>` must change the output.
3. **Detach the chain.** The loss stays bit-identical while the gradients move.
   If detaching changed nothing, backprop-through-time — the only mechanism
   training the thoughts — would not be connected.
