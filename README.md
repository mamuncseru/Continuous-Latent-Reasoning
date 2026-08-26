# continuous_latent_reasoning

Coconut-style **continuous-latent reasoning** on a small open-weights model: the
model's last hidden state is fed straight back as its next input embedding for
`K` "thinking" steps, and only then does it decode a token answer. The reasoning
never passes through the vocabulary.

Compared against standard chain-of-thought on two reasoning datasets, measuring
**accuracy** and **tokens emitted**.

```
standard CoT     q → [tok][tok][tok] … → answer      reasoning squeezed through
                        ↑ argmax + embed              a ~50k-way discrete bottleneck

Coconut          q → <bot> → h₁ → h₂ → … → h_K → <eot> → answer
                             ↑____________|                 h_t is fed straight
                             hidden state = next embedding   back in, no sampling
```

## The result

**Latent reasoning helps when the task's difficulty is search, and hurts when it
is calculation.** It is not a drop-in replacement for chain-of-thought — it is a
different trade, and the problem decides which side you land on.

GPT-2 124M, 3 seeds, held-out test splits (GSM8k n=1301, ProsQA n=500):

| | GSM8k-Aug (arithmetic) | ProsQA (multi-hop search) |
| --- | --- | --- |
| chain-of-thought | **21.6%** @ 27.6 tokens | 80.3% @ 48.0 tokens |
| continuous latent | 8.7% @ 2.3 tokens | **90.6%** @ 8.2 tokens |

The mechanism is clearest split by reasoning depth. On ProsQA, CoT is the
joint-*best* arm at three hops and the *worst by thirty points* at five, while
latent reasoning mildly improves:

| ProsQA accuracy | 3 hops | 4 hops | 5 hops | Δ |
| --- | ---: | ---: | ---: | ---: |
| chain-of-thought | 0.901 | 0.790 | **0.614** | **−0.287** |
| continuous latent | 0.875 | 0.919 | **0.947** | **+0.072** |

Writing a chain forces a commitment at every step, and an argmax at hop two
cannot be revisited at hop four. A continuous thought is not forced to commit —
it can hold several candidate paths until later steps disambiguate. Arithmetic
gives no credit for that: `<<600*30/100=180>>` has exactly one right answer.

**But the filler-token control changes the conclusion.** A `pause` arm that
reserves the same slots with a *learned constant* instead of a fed-back hidden
state reaches 91.7% on ProsQA — as good as coconut, at 60% of the forward
passes. So the large effect is the **training regime** (reserved slots +
curriculum internalisation), not continuous feedback specifically. Continuous
feedback adds a small, consistent edge on arithmetic only (+1.2 points, 3/3
seeds), corroborated by the K sweep where coconut climbs and holds while pause
peaks and decays.

That is a weaker claim than "Coconut wins", and it is what these runs support.

**And at 4x the scale, the calculation finding gets stronger.** Re-running the
whole matrix on Qwen2.5-0.5B (494M) with an identical recipe: chain-of-thought
on GSM8k goes 0.216 -> **0.481**, while latent reasoning goes 0.087 -> 0.137 and
lands *level with answering directly* (`nocot` 0.147). The +2.8-point edge
latent reasoning held over the no-reasoning floor at 124M is gone. The binding
constraint looks like the **channel**, not the model: a fixed number of
continuous vectors cannot carry exact intermediate values, and a bigger model
does not widen it. On ProsQA everything saturates (coconut 1.000, cot 0.978,
floor 0.904), so that half of the claim becomes untestable at this scale rather
than confirmed — it needs a harder search benchmark, not a bigger model.

→ Full analysis with caveats: **[docs/findings.md](docs/findings.md)**
→ How to train one: **[docs/adaptation-procedure.md](docs/adaptation-procedure.md)**

## The four arms

Every arm runs the same code, the same hyperparameters and the same epoch
budget. The only difference is what occupies the reasoning slots — which is what
makes the comparison mean anything.

| arm | emits before the answer | isolates |
| --- | --- | --- |
| `cot` | full chain-of-thought, as tokens | the standard baseline |
| `nocot` | nothing | task priors / the floor |
| `coconut` | `K` continuous thoughts | latent reasoning |
| `pause` | `K` learnable `<pause>` tokens | extra compute, no feedback |

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest            # ~150 tests, CPU-only, no network
```

See the whole pipeline run end to end on CPU in about a minute:

```bash
.venv/bin/python examples/offline_demo.py
```

## Running the real thing

```bash
.venv/bin/python scripts/prefetch.py            # compute nodes have no egress
sbatch scripts/slurm_run.sh --arm coconut --dataset prosqa --k-sweep
./scripts/submit_matrix.sh                      # the full arm x dataset matrix
./scripts/submit_matrix.sh --model qwen         # same recipe, Qwen2.5-0.5B
./scripts/submit_matrix.sh --seed 1             # a replication
.venv/bin/python -m latentreason.report --results results
```

Each run writes a self-describing directory — the exact config, the training
log, per-stage and K-sweep metrics, and every generation:

```
results/prosqa-coconut-seed0/
├── config.json          the config that produced this, round-trippable
├── metrics.json         final + per-stage + K sweep + environment
├── generations.jsonl    every prediction, for error analysis
├── train_log.jsonl
└── checkpoint/
```

## Datasets

Both are the canonical sets, fetched from the repos the papers published, and
cached on first use.

- **GSM8k-Aug** — 385,620 grade-school arithmetic problems whose chains are
  reduced to bare `<<a*b=c>>` steps. Released with Deng et al.'s implicit-CoT
  work; the set Coconut trains on.
- **ProsQA** — 17,886/300/500, released with Coconut. Multi-hop entailment over
  a DAG of invented concepts with distractor branches, ending in a two-way
  choice.

`latentreason/data/synthetic.py` mirrors both shapes in miniature so the test
suite and the demo never touch the network.

## Layout

| Path | What it holds |
| --- | --- |
| `latentreason/models/coconut.py` | the latent loop — the heart of the project |
| `latentreason/curriculum.py` | what each arm trains on, and in what order |
| `latentreason/train.py` | multi-stage curriculum trainer |
| `latentreason/generate.py` | latent-aware decoding + token accounting |
| `latentreason/evaluate.py` | accuracy, tokens, compute |
| `latentreason/report.py` | tables and figures |
| `docs/` | the adaptation procedure and the findings |

## Reference

- Hao et al., *Training Large Language Models to Reason in a Continuous Latent
  Space* (2024) — Coconut.
- Goyal et al., *Think before you speak: Training LLMs with pause tokens*
  (2024) — the pause-token control arm.
