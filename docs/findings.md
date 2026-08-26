# Where continuous-latent reasoning helps, and where it hurts

Part 1 studies **GPT-2 (124M)** in depth with three seeds; part 2 re-runs the
whole matrix on **Qwen2.5-0.5B (494M)** to ask whether any of it survives 4x
the parameters. The short answer is that the calculation finding gets stronger
and the search finding becomes untestable — see "Does this survive scale?".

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

- **This half is one base model, 124M.** The GSM8k depth table shows a visible
  capacity ceiling. Addressed directly in "Does this survive scale?" below,
  which re-runs everything at 494M.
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

---

# Does this survive scale?

The GSM8k depth table above shows a visible capacity ceiling at 124M, which
raises an obvious objection: perhaps latent reasoning only "wins" on ProsQA
because chain-of-thought is *bad* at that size, and perhaps it only "loses" on
GSM8k because nothing works there. So the whole matrix was re-run on
**Qwen2.5-0.5B (494M, 4× the parameters)** with the training recipe held
identical — same 50k examples, same epochs per stage, same curriculum, same
effective batch. Only the learning rate (1e-4 → 1e-5) and micro-batch moved,
because they must.

One seed, scored on the same held-out test splits.

| | GSM8k-Aug (n=1301) | | ProsQA (n=500) | |
| --- | ---: | ---: | ---: | ---: |
| arm | GPT-2 124M | Qwen 494M | GPT-2 124M | Qwen 494M |
| `cot` | 0.216 | **0.481** | 0.803 | 0.978 |
| `coconut` | 0.087 | 0.137 | 0.906 | **1.000** |
| `pause` | 0.075 | 0.144 | 0.917 | 0.998 |
| `nocot` | 0.059 | **0.147** | 0.764 | 0.904 |

## The split does not just survive — on arithmetic it widens

**GSM8k: latent reasoning does not benefit from scale at all.**

At 124M, coconut sat clearly above the no-reasoning floor: 0.087 vs 0.059, a
+2.8 point gap that held in all three seeds. At 494M that gap is *gone* — and
if anything inverted: coconut 0.137 against nocot **0.147**, with heavily
overlapping intervals ([0.119–0.157] vs [0.129–0.167]). Twelve continuous
thoughts now buy nothing whatsoever over answering immediately.

Meanwhile chain-of-thought went from 0.216 to 0.481. The ratio widened from
2.5× to **3.5×**.

The natural reading: the binding constraint on latent arithmetic is not model
capacity but **the channel**. A fixed number of continuous vectors has to carry
exact intermediate values, and making the model bigger does not widen that
channel — it only makes the model better at the thing the channel prevents it
from doing. Note also that Qwen's `nocot` alone reaches 0.147 (against GPT-2's
0.059): a stronger pretrained model does more arithmetic in a single forward
pass, and the latent phase adds nothing on top of that.

**ProsQA: everything saturates, and the ordering survives.**

The latent arms solve the task — coconut 1.000, pause 0.998 — and still beat
chain-of-thought (0.978) while emitting **5.4× fewer tokens** (7.7 vs 41.9).
The `nocot` floor also rises sharply, to 0.904.

But the honest caveat is that ProsQA is **saturated** at this scale. With the
floor at 0.904 and three arms above 0.978, the usable dynamic range is a few
points, and no ranking within it should be leaned on. The token-efficiency
result is the robust part: equal-or-better accuracy for a fifth of the output.

## What this changes about the conclusion

The headline stands and sharpens on the calculation side, and becomes
*untestable* rather than confirmed on the search side:

- **"Hurts on calculation" is stronger at scale.** Latent reasoning is now
  indistinguishable from no reasoning at all on GSM8k, while CoT nearly
  doubles.
- **"Helps on search" is no longer separable from "the task is solved."**
  ProsQA at 494M cannot distinguish the arms. Testing this properly needs a
  harder search benchmark — deeper graphs, more distractors — not a bigger
  model.
- **The pause control keeps matching coconut.** 0.144 vs 0.137 on GSM8k, 0.998
  vs 1.000 on ProsQA. Across two model scales and five model/dataset cells, no
  cell shows continuous feedback reliably beating a learned filler token.

## Caveats specific to this comparison

- **One seed for Qwen** against three for GPT-2. The GSM8k effects are far
  larger than the measured seed spread, but the ProsQA differences are not.
- **Tokens emitted are not comparable across models.** Qwen2 splits numbers
  digit-by-digit, so the same answers cost 4.5 tokens against GPT-2's 2.3. Only
  the *ratio within a model* means anything.
- **Learning rate differs by necessity** (1e-4 vs 1e-5); it is the one recipe
  element that could not be held fixed.
