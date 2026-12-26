# Getting Started

This page takes you from a fresh clone to a passing 160-test suite and a full
four-arm CPU demo in a couple of minutes. Nothing here needs a GPU or a network
download.

---

## Requirements

- **Python 3.11** (3.10+ works).
- `torch==2.5.1`, `transformers==4.57.3`, `datasets==3.6.0`,
  `accelerate==1.14.0`, `numpy<2`, `matplotlib`, `pytest`.
- A CPU build of PyTorch is enough for the test suite, all tutorials, and the
  offline demo. A single 46 GB GPU (A40 or similar) is needed for the full
  GPT-2 / Qwen2.5-0.5B training runs.

## Install

```bash
git clone https://github.com/mamuncseru/Continuous-Latent-Reasoning.git
cd Continuous-Latent-Reasoning

python3.11 -m venv .venv
# For GPU training (CUDA 12.1):
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# Or for CPU-only local work, omit the --index-url line and let requirements.txt install torch.
.venv/bin/pip install -r requirements.txt
```

!!! note "NumPy pin"
    `requirements.txt` pins `numpy<2` to match PyTorch 2.5.1 wheels compiled
    against NumPy 1.x.

---

## Step 1: Run the test suite

```bash
.venv/bin/python -m pytest
```

You should see **160 passed** (CPU-only, no network required; takes ~90 seconds
on CPU because several tests run miniature end-to-end curriculum training).

Key checks enforced by the test suite:

- `tests/test_model.py` compares `CoconutLM` against a naive full-recompute
  reference on ragged latent counts, verifies that perturbing the `<latent>`
  embedding row leaves hidden states unchanged while perturbing `<pause>`
  changes them, and verifies BPTT gradient flow through the latent chain.
- `tests/test_curriculum.py` verifies that unstaged arms (`cot`, `nocot`)
  receive the same total epoch budget as staged arms (`coconut`, `pause`).
- `tests/test_data.py` verifies stage-aware encoding, loss masking, and
  left-padded alignment (`align_latents`).

## Step 2: Run the offline four-arm demo

```bash
.venv/bin/python examples/offline_demo.py
```

This trains a miniature 2-layer GPT-2 (`n_embd=96`) through a 2-stage
curriculum on 32 synthetic chained-arithmetic examples for each of the four
arms, taking about one minute on CPU:

```text
training cot      ... 19s
training nocot    ... 5s
training coconut  ... 15s
training pause    ... 13s

arm        accuracy  tokens out  latent  fwd passes
---------------------------------------------------
cot            0.78        23.6       0        33.0
nocot          1.00         2.3       0         4.0
coconut        0.44         2.3       2         7.0
pause          0.41         2.3       2         4.0
```

How to read the columns:

| Column | Meaning |
| --- | --- |
| `accuracy` | Exact-match accuracy on the final answer after `###` |
| `tokens out` | Visible tokens decoded after `<eot>`, excluding EOS |
| `latent` | Silent forward passes in the latent phase (`K`) |
| `fwd passes` | Total compute: latent passes plus decode passes |

!!! note "Pipeline demo, not a scientific result"
    The offline demo evaluates a 2-layer model on its own training set so it
    finishes in a minute on CPU. Accuracy there reflects how easily each output
    format is memorised (`nocot` is shortest, `cot` is longest). The meaningful
    column in the demo is **tokens out** (~2.3 vs. ~23.6). Real generalisation
    results are on the [Results](results.md) page.

## Step 3: Inspect a resolved experiment config

```bash
.venv/bin/python -m latentreason.run --print-config --arm coconut --dataset prosqa --k-sweep
```

Passing `--dataset prosqa` or `--dataset gsm8k` automatically applies the
dataset-specific defaults (`max_length=640`, `thoughts_per_step=1` for ProsQA;
`max_length=256`, `thoughts_per_step=2` for GSM8k-Aug). Any explicit CLI flag
overrides both defaults and `--config`.

---

## What next

- Walk through the full training, rescoring, and reporting pipeline in the
  [End-to-End Guide](end-to-end.md).
- Read [Concepts](concepts.md) for the latent loop, the pause-token control,
  and the curriculum.
- Work through the CPU-only [Tutorials](tutorials/index.md).
- Jump straight to the [Results](results.md).
