# Where continuous-latent reasoning helps, and where it hurts

> **Status: provisional.** Numbers below are seed 0 (round 2). A three-seed
> replication is running; the comparisons flagged *unresolved* are exactly the
> ones it exists to settle. Everything marked *robust* rests on gaps far larger
> than the measured run-to-run variance.

Base model GPT-2 (124M). 50,000 GSM8k-Aug training examples / all 17,886 ProsQA.
Every arm gets an identical epoch budget, identical hyperparameters, and the
same code path — the only difference is what occupies the reasoning slots.

## The one-line answer

Latent reasoning helps when the task's difficulty is **search**, and hurts when
it is **calculation**. It is not a general-purpose replacement for chain-of-
thought; it is a different trade, and which side you land on is decided by the
problem, not by the method.

## The headline numbers

**GSM8k-Aug** (n=494) — arithmetic word problems

| arm | accuracy | 95% CI | tokens emitted |
| --- | ---: | --- | ---: |
| `cot` | **0.243** | 0.207–0.283 | 27.8 |
| `coconut` | 0.089 | 0.067–0.117 | 2.3 |
| `pause` | 0.059 | 0.041–0.083 | 2.3 |
| `nocot` | 0.055 | 0.038–0.078 | 2.3 |

**ProsQA** (n=300) — multi-hop entailment with distractors

| arm | accuracy | 95% CI | tokens emitted |
| --- | ---: | --- | ---: |
| `pause` | **0.940** | 0.907–0.962 | 8.2 |
| `coconut` | 0.910 | 0.872–0.937 | 8.2 |
| `cot` | 0.817 | 0.769–0.856 | 45.7 |
| `nocot` | 0.780 | 0.730–0.823 | 8.3 |

CoT wins arithmetic by 2.7×. The latent arms win search by 9–12 points **while
emitting 5.6× fewer tokens**.

## Why: the depth breakdown

Aggregate accuracy hides the mechanism. Split by how many reasoning steps a
problem actually needs:

**ProsQA, accuracy by hop count**

| arm | 3 hops (n=124) | 4 hops (n=133) | 5 hops (n=36) |
| --- | ---: | ---: | ---: |
| `cot` | 0.94 | 0.77 | **0.58** |
| `coconut` | 0.90 | 0.92 | **0.92** |
| `pause` | 0.93 | 0.95 | 0.92 |
| `nocot` | 0.80 | 0.77 | 0.81 |

**CoT is the best arm at three hops and the worst at five.** It does not
degrade gracefully — it falls 36 points across two extra hops while the latent
arms stay flat.

This is the mechanism the method predicts. Writing a chain in tokens forces the
model to *commit* at every step: it must name one concept, and an argmax at hop
two cannot be revisited at hop four. A continuous thought is not forced to
commit — it can carry weight on several candidate paths at once and let the
later steps disambiguate. When the task has distractor branches, that is
precisely the property that matters, and its value grows with depth.

**GSM8k-Aug, accuracy by chain length**

| arm | 1 step | 2 steps | 3 steps | 4 steps | 5 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cot` | 0.35 | **0.45** | 0.21 | 0.08 | 0.06 |
| `coconut` | 0.15 | 0.13 | 0.08 | 0.08 | 0.02 |
| `pause` | 0.04 | 0.10 | 0.07 | 0.01 | 0.04 |
| `nocot` | 0.08 | 0.08 | 0.06 | 0.03 | 0.04 |

The inverse. CoT's advantage is concentrated where the chain is short enough
for a 124M model to get every arithmetic step right, and it is enormous there
(0.45 vs 0.13 at two steps). Past four steps every arm collapses to near the
floor — the model has run out of capacity, not out of reasoning format.

Arithmetic gives no credit for holding several candidates. `<<600*30/100=180>>`
has exactly one right answer, and a superposition over plausible-looking
numbers is worth nothing.

Every arm emits a well-formed number — the failure is never formatting, it is
arithmetic. Median relative error among wrong answers is 0.53 for coconut and
0.70 for cot, and only 4% of coconut's errors land within 10% of the target, so
these are not near-misses.

One tempting over-reading, checked and discarded: about 8% of coconut's numeric
errors are off by exactly 2× or 0.5×, which looks like a model tracking the
problem's structure and dropping a single operation. But `pause` (7.6%) and
`nocot` (6.7%) show the same rate, and neither does any reasoning worth the
name. Doubling and halving slips are a property of this data, not evidence
about the latent chain.

## Does the thought have to be continuous?

This is the question the `pause` arm exists to answer, and the honest report is
that **these runs do not settle it — and on ProsQA the filler-token control
actually won.**

Three pieces of evidence, pointing in different directions:

**1. On GSM8k the continuous state clearly carries something.** The K sweep,
same trained model, varying only how many thoughts it takes at inference:

| K | 0 | 2 | 4 | 6 | 8 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `coconut` | 0.055 | 0.073 | **0.091** | 0.085 | 0.087 | 0.089 |
| `pause` | 0.051 | 0.067 | 0.077 | 0.067 | 0.057 | **0.059** |

Coconut climbs and holds; pause peaks at K=4 and then *decays*. Extra filler
positions eventually hurt, extra continuous thoughts do not. Something is being
computed and carried across the latent chain that a learned constant is not.

**2. On ProsQA the thoughts barely matter at inference.** Same sweep:
coconut goes 0.905 at K=0 to 0.915 at K=6 — about one point. The trained model
answers nearly as well with *no latent phase at all*. Whatever the curriculum
taught it, it is mostly resident in the question-encoding pass, not in the
thoughts taken afterwards.

**3. The coconut/pause gap is inside the noise.** Two runs of the identical
config and seed differed by 6.0 points on `prosqa-pause` and 3.5 on
`gsm8k-coconut` — float non-associativity in the backward pass, amplified by
long sequences and the multi-pass loop. Several arms reproduced bit-identically
(`gsm8k-cot`, `nocot`, `pause`: Δ0.000), so this is not sloppiness in the
harness; it is a real property of these runs. A 3-point difference between arms
means nothing against a 6-point run-to-run swing.

The defensible reading today: **most of the ProsQA win comes from the training
regime — reserving reasoning slots and internalising the chain through a
curriculum — rather than specifically from feeding back a hidden state.** The
continuous state adds something measurable on GSM8k (where the K sweep
separates cleanly) and something within noise on ProsQA.

## What this costs

Continuous thoughts are silent, not free. K thoughts are K+1 *sequential*
forward passes, and they cannot be batched along the sequence the way tokens
can. Per example on ProsQA: coconut spends 17.5 forward passes to cot's 63.9,
so it is still well ahead — but the pause arm reaches the same accuracy in
10.4, because filler tokens need no feedback and train in a single bulk pass.

If tokens emitted is what you are optimising (latency to first answer, context
budget, API cost), the latent arms are a 5.6× win on ProsQA at *better*
accuracy. If total compute is what you are optimising, the pause control is the
cheaper way to buy most of the same benefit.

## Caveats worth stating

- **One base model, 124M.** Everything here may change with scale; the
  capacity ceiling is visible in the GSM8k depth table.
- **Reduced training set.** 50k of GSM8k-Aug's 385k. Absolute accuracies are
  below the published Coconut figures, which train on all of it.
- **ProsQA is a two-way choice**, so 0.50 is chance and the interesting range
  is compressed.
- **Greedy decoding only.** No sampling, no self-consistency — which is a
  format that specifically favours chain-of-thought and is not tested here.
