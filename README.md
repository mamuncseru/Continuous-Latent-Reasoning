# continuous_latent_reasoning

Coconut-style **continuous-latent reasoning** on a small open-weights model:
the model's last hidden state is fed back as its next input embedding for `K`
"thinking" steps, and only then does it decode a token answer. The reasoning
never passes through the vocabulary.

Compared against standard chain-of-thought on two reasoning datasets, measuring
**accuracy** and **tokens emitted**.

> Status: **Phase 0 complete** (scaffold). See [ROADMAP.md](ROADMAP.md) for the
> plan and current progress.

## The idea in one picture

```
standard CoT     q → [tok][tok][tok] … → answer      reasoning squeezed through
                        ↑ argmax + embed              a ~50k-way discrete bottleneck

Coconut          q → <bot> → h₁ → h₂ → … → h_K → <eot> → answer
                             ↑____________|                 h_t is fed straight
                             hidden state = next embedding   back in, no sampling
```

Each continuous thought costs one forward pass, so `K` thoughts mean `K+1`
sequential passes with the KV cache reused. Gradients flow back through the
entire chain — the thoughts are supervised only by the answer that follows.

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest        # all offline, CPU-only
```

Real training runs go to the SLURM `gpu` partition:

```bash
srun -p gpu --gres=gpu:a40:1 .venv/bin/python -m latentreason.train --config <cfg.json>
```

## Layout

| Path | What it holds |
| --- | --- |
| `latentreason/config.py` | every knob an experiment needs, JSON round-trippable |
| `latentreason/data/` | GSM8k loader + ProsQA-style generator + collator |
| `latentreason/models/` | the latent-loop model and the baseline arms |
| `latentreason/train.py` | multi-stage curriculum trainer |
| `latentreason/evaluate.py` | accuracy and token accounting |
| `tests/` | offline tests, no GPU and no network required |

## Reference

- Hao et al., *Training Large Language Models to Reason in a Continuous Latent
  Space* (2024) — Coconut.
- Goyal et al., *Think before you speak: Training LLMs with pause tokens*
  (2024) — the pause-token control arm.
