# Continuous Latent Reasoning

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-db2777)](https://mamuncseru.github.io/Continuous-Latent-Reasoning/)
![Status](https://img.shields.io/badge/status-complete-22c55e)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)

Coconut-style **continuous-latent reasoning** on small open-weights language
models: the model's last hidden state is fed straight back as its next input
embedding for `K` silent thinking steps, and only then does it decode a token
answer. Compared against standard chain-of-thought, direct answering, and a
learnable pause-token control at matched training budgets on **GSM8k-Aug** and
**ProsQA** across **GPT-2 (124M)** and **Qwen2.5-0.5B (494M)**.

📖 **Documentation:** <https://mamuncseru.github.io/Continuous-Latent-Reasoning/>

```text
standard CoT     q → [tok][tok][tok] … → answer      reasoning squeezed through
                        ↑ argmax + embed              a ~50k-way discrete bottleneck

Coconut          q → <bot> → h₁ → h₂ → … → h_K → <eot> → answer
                             ↑____________|                 h_t is fed straight
                             hidden state = next embedding   back in, no sampling
```

## The question

> Where does continuous-latent reasoning help, and where does it hurt — and how
> much of the effect comes from continuous hidden-state feedback versus
> reserving reasoning slots with a curriculum?

## Headline result

**Latent reasoning helps when the task's difficulty is search, and hurts when it
is calculation — and at 4× scale the calculation gap widens.**

Held-out test splits (GSM8k-Aug `n = 1301`, ProsQA `n = 500`); GPT-2 averaged
over 3 seeds (observed min–max in parentheses), Qwen2.5-0.5B 1 seed with the
identical training recipe:

| Arm | GSM8k GPT-2 (124M) | GSM8k Qwen (494M) | ProsQA GPT-2 (124M) | ProsQA Qwen (494M) |
| --- | ---: | ---: | ---: | ---: |
| `cot` (tokens) | **0.216** (0.212–0.220) | **0.481** | 0.803 (0.788–0.814) | 0.978 |
| `coconut` (`K` continuous) | 0.087 (0.081–0.091) | 0.137 | 0.906 (0.874–0.930) | **1.000** |
| `pause` (`K` filler tokens) | 0.075 (0.069–0.084) | 0.144 | **0.917** (0.910–0.926) | 0.998 |
| `nocot` (answer only) | 0.059 (0.051–0.066) | 0.147 | 0.764 (0.760–0.768) | 0.904 |

Three mechanisms explain the table:

- **Search vs. calculation (depth breakdown).** On ProsQA (GPT-2), CoT is the
  joint-best arm at 3 hops (0.901) and the worst by 30 points at 5 hops
  (**0.614**, Δ = −0.287), while `coconut` climbs from 0.875 to **0.947**
  (Δ = +0.072) while emitting 5.7× fewer tokens (8.2 vs. 46.7). Early token
  commitments lock in wrong branches; latent thoughts do not have to commit.
  Arithmetic gives no credit for superposition: `<<600*30/100=180>>` has one
  right answer.
- **The pause-token control qualifies the search win.** Static `<pause>` tokens
  in the same slots reach **91.7%** on ProsQA at 60% of `coconut`'s forward
  passes (10.4 vs. 17.4). Most of the search gain belongs to the **training
  regime** (reserved slots + curriculum internalisation), not continuous
  feedback specifically. Continuous feedback adds a small, consistent edge on
  GPT-2 arithmetic only (+1.2 points, 3/3 seeds), corroborated by the K sweep
  where `coconut` climbs and holds while `pause` peaks at `K = 4` and decays.
- **4× scale sharpens the arithmetic limit.** On Qwen2.5-0.5B, CoT jumps from
  0.216 to **0.481** while `coconut` lands at 0.137 — level with answering
  directly (`nocot` 0.147). The binding constraint reads as the **channel**,
  not model capacity. On ProsQA every arm exceeds 0.90 and latent arms hit
  ceiling (1.000 / 0.998), so testing the search half at scale needs a harder
  benchmark.

See [Results](https://mamuncseru.github.io/Continuous-Latent-Reasoning/results/),
[docs/findings.md](docs/findings.md), and
[docs/adaptation-procedure.md](docs/adaptation-procedure.md) for the full
analysis and caveats.

## Quick start

```bash
git clone https://github.com/mamuncseru/Continuous-Latent-Reasoning.git
cd Continuous-Latent-Reasoning

python3.11 -m venv .venv
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest                 # 160 tests, CPU-only, no network
.venv/bin/python examples/offline_demo.py  # full 4-arm pipeline on CPU (~1 min)
```

For real GPU runs (datasets + base models cached once on the login node):

```bash
.venv/bin/python scripts/prefetch.py
.venv/bin/python scripts/prefetch.py --base-model Qwen/Qwen2.5-0.5B
./scripts/submit_matrix.sh                 # GPT-2, 4 arms x 2 datasets
./scripts/submit_matrix.sh --model qwen    # Qwen2.5-0.5B, identical recipe
.venv/bin/python scripts/rescore_all.py --split test
.venv/bin/python -m latentreason.report --results results --split test
```

## How the comparison is kept honest

| Arm | Emits before the answer | Isolates |
| --- | --- | --- |
| `cot` | Full chain-of-thought, as tokens | Standard discrete baseline |
| `nocot` | Nothing | Direct-answer floor / task priors |
| `coconut` | `K` continuous thoughts | Hidden-state feedback + curriculum |
| `pause` | `K` learnable `<pause>` tokens | Extra compute + curriculum, no feedback |

All four arms share one trainer, one evaluator, one sequence assembler
(`assemble()`), and an equalised total epoch budget
(`epochs_per_stage × (max_stage + 1)`). Evaluation reports both **tokens
emitted** (excluding EOS) and total **forward passes** (latent + decode).

## Status

| Phase | State |
| --- | --- |
| 0–1: Scaffold, data loaders (GSM8k-Aug, ProsQA, synthetic), stage-aware encoding | ✅ Done |
| 2–3: `CoconutLM` continuous loop, `cot` / `nocot` / `pause` arms | ✅ Done |
| 4–6: Curriculum trainer, latent-aware decoding, experiment harness, SLURM scripts | ✅ Done |
| 7–8: 24 GPT-2 A40 runs (3 seeds), test-split rescoring, report, figures, findings | ✅ Done |
| 9: 4× scale check on Qwen2.5-0.5B (8 runs, identical recipe) | ✅ Done |

The full plan and phase log are in [ROADMAP.md](ROADMAP.md).

## Layout

```text
latentreason/
  config.py          ExperimentConfig + special token constants
  curriculum.py      per-arm stage schedules and equalised epoch budgets
  data/              ReasoningExample, GSM8k-Aug/ProsQA loaders, synthetic mirrors, encoding, collate
  models/            CoconutLM continuous loop + tokenizer/model builders
  train.py           multi-stage curriculum trainer with length bucketing
  generate.py        latent-aware greedy decoding + token/pass accounting
  evaluate.py        exact-match scoring + wrong-branch tracking
  experiment.py      self-describing run directories
  rescore.py         re-evaluate saved checkpoints at any split or K
  report.py          markdown tables + light/dark figures
  run.py             CLI entry point
examples/            CPU-only offline four-arm demo
scripts/             prefetch, SLURM matrix submission, test-split rescoring
tests/               160 CPU-only unit and integration tests
docs/                documentation site, adaptation procedure, and findings
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.

## References

- Hao et al., *Training Large Language Models to Reason in a Continuous Latent
  Space* (2024) — Coconut.
- Goyal et al., *Think before you speak: Training LLMs with pause tokens*
  (2024) — the pause-token control arm.
