# Roadmap — continuous_latent_reasoning

Project in the **my_ten_agentic_ai** series: **Coconut-style continuous-latent
reasoning** on a small open-weights model. In latent mode the model's last
hidden state is fed straight back as the next input embedding — the reasoning
step never passes through the vocabulary — for `K` "thinking" steps before the
model decodes a token answer.

We compare it against standard chain-of-thought on two reasoning datasets and
measure **accuracy** and **tokens emitted**, then document the adaptation
procedure and where latent reasoning helps versus hurts.

One commit per phase; each phase leaves the repo working and tested. Every
phase is verifiable **offline on CPU** (tiny random-init models, synthetic
data). Real training runs go to the SLURM `gpu` partition (A40).

## Design

**Latent loop.** The sequence is laid out as

```
[question tokens] <bot> [K continuous thoughts] <eot> [answer tokens]
```

A continuous thought at position `t+1` *is* the last hidden state `h_t` — no
sampling, no argmax, no embedding-table lookup. That costs `K+1` sequential
forward passes per example (KV cache reused across them), and gradients flow
back through the whole chain, so the thoughts are trained only by the answer
loss that follows them.

**Four arms, one interface.** The pause-token arm is the control that
separates "extra forward passes" from "continuous feedback":

| Arm | What it emits before the answer | Isolates |
| --- | --- | --- |
| `cot` | full chain-of-thought, as tokens | the standard baseline |
| `nocot` | nothing | lower bound / task priors |
| `coconut` | `K` continuous thoughts | latent reasoning |
| `pause` | `K` learnable `<pause>` tokens | extra compute, no feedback |

**Two datasets, chosen to split the result.** The hypothesis under test is
that latent reasoning trades arithmetic precision for search breadth. Both are
the canonical sets, fetched from the repos the papers published:

- **GSM8k-Aug** (385,620 train) — grade-school arithmetic whose chains are
  reduced to bare `<<a*b=c>>` calculations, released with Deng et al.'s
  implicit-CoT work and the set Coconut trains on. Every step must be
  numerically *right*; expected to favour CoT. 93% of examples have ≤4 steps,
  99% ≤6, which is what sets the curriculum depth at `max_stage=6`.
- **ProsQA** (17,886 train / 300 valid / 500 test) — released with Coconut.
  Multi-hop entailment over a DAG of invented concepts with distractor
  branches, ending in a two-way choice; the hard part is *search*, not
  calculation. Expected to favour latent reasoning, which can hold several
  candidate paths at once instead of committing to one in tokens. 3–6 steps.

`latentreason/data/synthetic.py` mirrors both shapes in miniature so the test
suite and the offline demo never touch the network.

**Base models.** GPT-2 (124M) — the canonical Coconut base, small enough to run
the full curriculum many times on one A40 — and Qwen2.5-0.5B (494M) for the
scale check, run through the identical recipe.

## Phases

- [x] **Phase 0 — Scaffold.** Git repo, `.venv`, pinned deps, package
  skeleton, pytest config, this roadmap, GPU/SLURM smoke test.
- [x] **Phase 1 — Data layer.** Unified `ReasoningExample` schema
  (question / list of CoT steps / answer); GSM8k-Aug and ProsQA loaders with
  download-once caching; seeded synthetic mirrors of both for offline tests;
  special tokens (`<bot>`, `<eot>`, `<latent>`, `<pause>`); stage-aware
  encoding that builds the mixed token/latent sequence and its loss mask; and
  a collator that locates each example's contiguous latent run.
- [x] **Phase 2 — The Coconut model.** `CoconutLM` wrapper around any causal
  HF model: multi-pass forward that reuses the KV cache, splices each new
  hidden state into the next input embedding, supports **per-example**
  latent counts inside a batch, and keeps the graph intact for BPTT. Tests
  assert gradient flow through the latent chain and equivalence with the
  plain model when `K=0`.
- [x] **Phase 3 — Baselines.** `cot`, `nocot` and `pause` arms behind the same
  `forward`/`generate` interface, so the trainer and evaluator never branch
  on arm.
- [x] **Phase 4 — Curriculum trainer.** Coconut's multi-stage schedule: at
  stage `k` the first `k` CoT steps are replaced by `k × c` continuous
  thoughts and the loss covers only the remaining text. Optimizer/scheduler,
  gradient accumulation, mixed precision, resumable checkpoints, JSONL
  metrics, per-stage validation.
- [x] **Phase 5 — Generation & evaluation.** Latent-aware greedy decoding
  (run the latent phase, then decode from `<eot>`), answer extraction and
  exact match, and full token accounting: **tokens emitted**, latent steps,
  forward passes, wall-clock latency.
- [x] **Phase 6 — Experiment harness.** Config-driven runs, the
  arm × dataset matrix, a K sweep, SLURM submission scripts, results
  persisted under `results/<run_id>/`.
- [x] **Phase 7 — Training runs on A40.** 24 runs: 4 arms x 2 datasets x 3
  seeds, on the `gpu` partition. Re-scored on the held-out test splits from
  saved checkpoints (GSM8k 1301, ProsQA 500).
- [x] **Phase 8 — Analysis, report, docs.** Accuracy-vs-tokens tradeoff,
  accuracy-by-reasoning-depth, K sweep and curriculum figures (light + dark);
  error analysis; the written [training/adaptation procedure](docs/adaptation-procedure.md)
  and the [helps-vs-hurts findings](docs/findings.md), grounded in this repo's
  measurements.
- [x] **Phase 9 — Scale check.** Re-run the whole matrix on Qwen2.5-0.5B
  (494M, 4x GPT-2) with the training recipe held identical, to test whether the
  helps-vs-hurts split is an artifact of a model too small to do arithmetic.
  It is not: on GSM8k the CoT advantage *widens* (2.5x -> 3.5x) while latent
  reasoning falls level with the no-reasoning floor. ProsQA saturates, so the
  search half becomes untestable at this scale.

## Result

Latent reasoning **helps on search and hurts on calculation**. On ProsQA it
beats chain-of-thought by ~10 points while emitting 5.9x fewer tokens; on
GSM8k-Aug chain-of-thought is 2.5x better. The mechanism shows in the depth
breakdown: across 3->5 hops CoT falls 0.901 -> 0.614 while latent reasoning
rises 0.875 -> 0.947.

The pause-token control qualifies the story: filler tokens in the same slots
match latent reasoning on ProsQA at 60% of the compute, so most of the search
win belongs to the **training regime** (reserved slots + curriculum), not to
continuous feedback. Continuous feedback contributes a small, consistent edge
on arithmetic only (+1.2 points, 3/3 seeds).

**At 4x scale (Qwen2.5-0.5B, identical recipe) the calculation half sharpens
and the search half saturates.** GSM8k: cot 0.216 -> 0.481 while coconut
0.087 -> 0.137, landing level with answering directly (nocot 0.147). The edge
latent reasoning held over the floor at 124M is gone — the binding constraint
reads as the channel, not the model. ProsQA: every arm above 0.90 and the
latent arms at ceiling (1.000 / 0.998), so the ordering survives but the
dynamic range does not. Across both scales, no cell shows continuous feedback
reliably beating a learned filler token.

## Reference

Hao et al., *Training Large Language Models to Reason in a Continuous Latent
Space* (2024) — "Coconut". Goyal et al., *Think before you speak: Training
LLMs with pause tokens* (2024) — the pause-token control.
