# Feedback transforms & ablations

`CoconutLM` exposes two built-in ablation knobs via `ModelConfig` and the CLI
(`latentreason.run`) so you can test the mechanics of continuous feedback
without modifying model code.

---

## 1. Feedback transforms (`--feedback-transform`)

On GPT-2, the mean L2 norm of an input embedding row is **3.9**, while the mean
L2 norm of a final hidden state is **168** — a ~40× scale mismatch. Feeding the
raw hidden state back hands layer 0 an input far outside its pretraining
distribution.

Three transforms are implemented in `CoconutLM._transform_thought`:

| Option | Behaviour | Notes |
| --- | --- | --- |
| `identity` (default) | Feeds `h_{t-1}` straight back unchanged | Matches published Coconut; relies on curriculum to adapt |
| `rescale` | Normalises `h_{t-1}` to the embedding table's mean row norm | Zero extra parameters; eliminates the 40× norm jump |
| `linear` | Applies a learned bias-free `Linear(H, H)` initialised to `I` | Starts identical to `identity` and must earn any departure |

Example CLI usage:

```bash
.venv/bin/python -m latentreason.run \
  --arm coconut --dataset gsm8k \
  --feedback-transform rescale \
  --run-id gsm8k-coconut-rescale
```

---

## 2. Cutting backprop-through-time (`--detach-feedback`)

Continuous thoughts have no direct target; their only training signal arrives
from the answer loss flowing backwards through the chain of latent passes.

Passing `--detach-feedback` inserts `.detach()` before each fed-back hidden
state (`CoconutLM.forward`). Forward arithmetic stays bit-identical, but no
gradient crosses a latent slot. Comparing a standard `coconut` run against a
`--detach-feedback` run measures how much of the model's learning comes from
true BPTT through the latent chain versus single-step adaptation.

```bash
.venv/bin/python -m latentreason.run \
  --arm coconut --dataset prosqa \
  --detach-feedback \
  --run-id prosqa-coconut-detached
```

---

## 3. Stage mixing (`--stage-mix-prob`)

Training strictly stage-by-stage can cause the model to forget earlier text
chains before the next stage arrives. Setting `--stage-mix-prob 0.1` draws a
random stage from `0 .. max_stage` for 10% of training examples in each step
(matching Coconut's `uniform_prob` option in `latentreason/curriculum.py`).
