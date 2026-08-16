# Where continuous-latent reasoning helps, and where it hurts

GPT-2 (124M). 50,000 GSM8k-Aug training examples / all 17,886 ProsQA. Every arm
gets an identical epoch budget, identical hyperparameters and the same code
path — the only difference is what occupies the reasoning slots.

**3 seeds per cell**, scored on the held-out **test** splits (GSM8k 1301,
ProsQA 500). Ranges below are the observed min–max across seeds; they are the
honest uncertainty statement, and they matter, because the run-to-run spread in
these experiments is comparable to some of the effects people want to read.

## The one-line answer

Latent reasoning helps when the task's difficulty is **search**, and hurts when
it is **calculation**. It is not a general replacement for chain-of-thought; it
is a different trade, and the problem decides which side you land on.

## The headline numbers

**GSM8k-Aug** (n=1301) — arithmetic word problems

| arm | accuracy (mean, range) | tokens emitted | fwd passes |
| --- | ---: | ---: | ---: |
| `cot` | **0.216** (0.212–0.220) | 27.6 | 66.1 |
| `coconut` | 0.087 (0.081–0.091) | 2.3 | 18.3 |
| `pause` | 0.075 (0.069–0.084) | 2.3 | 5.3 |
| `nocot` | 0.059 (0.051–0.066) | 2.3 | 5.2 |

**ProsQA** (n=500) — multi-hop entailment with distractors

| arm | accuracy (mean, range) | tokens emitted | fwd passes |
| --- | ---: | ---: | ---: |
| `pause` | **0.917** (0.910–0.926) | 8.2 | 10.4 |
| `coconut` | 0.906 (0.874–0.930) | 8.2 | 17.4 |
| `cot` | 0.803 (0.788–0.814) | 48.0 | 108.0 |
| `nocot` | 0.764 (0.760–0.768) | 8.2 | 10.4 |

CoT wins arithmetic by 2.5×. On search the latent arms beat it by ~10 points
**while emitting 5.9× fewer tokens and using 6–10× less compute** — the rare
case where nothing is being traded away.

## Why: the depth breakdown

The aggregate hides the mechanism. Split by how many reasoning steps a problem
actually needs (3 seeds pooled):

**ProsQA, accuracy by hop count**

| arm | 3 hops | 4 hops | 5 hops | Δ(5−3) |
| --- | ---: | ---: | ---: | ---: |
| `cot` | 0.901 | 0.790 | **0.614** | **−0.287** |
| `coconut` | 0.875 | 0.919 | **0.947** | **+0.072** |
| `pause` | 0.909 | 0.914 | 0.932 | +0.023 |
| `nocot` | 0.752 | 0.774 | 0.763 | +0.011 |

**At three hops chain-of-thought is the joint-best arm. At five it is the worst
by thirty points.** It does not degrade gracefully — it falls off a cliff while
the latent arms mildly *improve*.

This is the mechanism the method predicts. Writing a chain in tokens forces a
commitment at every step: the model must name one concept, and an argmax at hop
two cannot be revisited at hop four. A continuous thought is not forced to
commit — it can carry weight across several candidate paths and let later steps
disambiguate. With distractor branches in the graph, that is exactly the
property that matters, and its value grows with depth.

**GSM8k-Aug, accuracy by chain length**

| arm | 1 step | 2 steps | 3 steps | 4 steps | 5 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cot` | 0.231 | **0.373** | 0.223 | 0.134 | 0.080 |
| `coconut` | 0.077 | 0.153 | 0.069 | 0.054 | 0.068 |
| `pause` | 0.087 | 0.142 | 0.058 | 0.041 | 0.051 |
| `nocot` | 0.056 | 0.103 | 0.056 | 0.034 | 0.036 |

The inverse: CoT leads at *every* depth, by the widest margin where a 124M
model can actually complete the arithmetic. Nothing here rewards holding
several candidates — `<<600*30/100=180>>` has exactly one right answer, and a
superposition over plausible numbers is worth nothing.

Every arm emits a well-formed number; the failure is never formatting, it is
arithmetic. Median relative error among coconut's wrong answers is 0.53 and
only 4% land within 10% of the target, so these are not near-misses.

*(One tempting over-reading, checked and discarded: ~8% of coconut's numeric
errors are off by exactly 2× or 0.5×, which looks like a model tracking the
structure and dropping one operation. But `pause` shows 7.6% and `nocot` 6.7%,
and neither does any reasoning worth the name. Doubling slips are a property of
this data, not evidence about the latent chain.)*

## Does the thought have to be *continuous*?

This is what the `pause` arm — same slots, same curriculum, but a learned
constant instead of a fed-back hidden state — exists to answer. **Mostly, no.**

| dataset | coconut − pause, per seed | mean |
| --- | --- | ---: |
| GSM8k | +0.007, +0.008, +0.022 | **+0.012** (3/3 seeds) |
| ProsQA | +0.004, +0.016, −0.052 | −0.011 (2/3 seeds) |

On **GSM8k** continuous feedback gives a small but directionally consistent
edge: coconut wins all three seeds, by 1.2 points on average. The K sweep
corroborates it — same trained model, varying only K at inference:

| K | 0 | 2 | 4 | 6 | 8 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `coconut` | 0.055 | 0.073 | **0.091** | 0.085 | 0.087 | 0.089 |
| `pause` | 0.051 | 0.067 | 0.077 | 0.067 | 0.057 | 0.059 |

Coconut climbs and holds; pause peaks at K=4 then *decays*. Extra filler
positions eventually hurt; extra continuous thoughts do not. Something is being
computed and carried across the chain that a learned constant is not.

On **ProsQA** there is no reliable difference — the seeds straddle zero, and
one seed swings 5 points. And the thoughts barely matter at inference there:
coconut scores 0.905 at K=0 and 0.915 at K=6. The trained model answers nearly
as well with *no latent phase at all*.

**The honest conclusion: the large effect is the training regime — reserving
reasoning slots and internalising the chain through a curriculum — not the
continuous feedback specifically.** Continuous thoughts add a small, consistent
increment on arithmetic and nothing measurable on search. On ProsQA the filler
control is strictly better value, matching coconut's accuracy at 60% of its
forward passes.

That is a weaker claim than "Coconut wins," and it is what these runs support.

## What it costs

Continuous thoughts are silent, not free. K thoughts are K+1 **sequential**
forward passes that cannot be batched along the sequence the way tokens can.
Per ProsQA example: cot 108.0 passes, coconut 17.4, pause 10.4. Coconut is far
cheaper than writing the chain out, and consistently dearer than filler.

If you are optimising **tokens emitted** — latency to answer, context budget,
API cost — the latent arms are a 5.9× win on search at better accuracy. If you
are optimising **total compute**, the pause control buys most of the same
benefit for less.

## Caveats

- **One base model, 124M.** The GSM8k depth table shows a visible capacity
  ceiling; all of this may change with scale.
- **50k of GSM8k-Aug's 385k** training examples, so absolute accuracies sit
  below the published Coconut figures.
- **ProsQA is a two-way choice**, so 0.50 is chance and the useful range is
  compressed.
- **Greedy decoding only.** No sampling and no self-consistency — a setting
  that specifically favours chain-of-thought and is not tested here.
- **Run-to-run variance is real.** Two runs of an identical config and seed
  differed by up to 6 points on ProsQA (float non-associativity in the backward
  pass, amplified by long sequences and the multi-pass loop). Several arms
  reproduce bit-identically, so this is a property of these runs, not a harness
  bug. Any single-seed difference under ~5 points on ProsQA is noise.
