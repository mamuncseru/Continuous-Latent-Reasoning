# 01 · Inside the latent loop

This tutorial walks through `CoconutLM.forward` on a miniature 2-layer GPT-2
and runs the sharpest check that continuous feedback is actually happening:
perturbing the `<latent>` embedding row and verifying that the hidden states
do not move by a single bit.

---

## 1. Build a tiny model and a latent batch

`build_tiny_model` constructs a 2-layer GPT-2 with dropout disabled so repeated
forward passes over the same input agree bit-for-bit.

```python
import torch
from latentreason.data import (
    CurriculumSpec, SpecialIds, assemble, collate, pre_encode,
    synthetic_arithmetic,
)
from latentreason.models import build_tiny_model, build_tokenizer

tok = build_tokenizer("gpt2")
ids = SpecialIds.from_tokenizer(tok)
arith = synthetic_arithmetic(2, seed=0)

model = build_tiny_model(tok, arm="coconut", n_layer=2, n_embd=32, seed=0)
model.eval()

spec = CurriculumSpec(arm="coconut", stage=2, thoughts_per_step=2, max_stage=3)
batch = collate(
    [assemble(pre_encode(e, tok), spec, ids) for e in arith],
    ids.pad,
    align_latents=True,
)
out = model(batch, compute_loss=True)

print(f"batch shape: {tuple(batch.input_ids.shape)}")
print(f"latent_start: {batch.latent_start.tolist()}, n_latent: {batch.n_latent.tolist()}")
print(
    f"forward_passes={out.n_forward_passes}, "
    f"latent_passes={out.n_latent_passes}, "
    f"loss={out.loss.item():.4f}"
)
```

Real output:

```text
batch shape: (2, 36)
latent_start: [20, 20], n_latent: [4, 4]
forward_passes=6, latent_passes=4, loss=10.8606
```

Why `forward_passes=6` for `latent_passes=4`?

- **Pass 0:** columns `[0, 20)` — the question and `<bot>`, in bulk.
- **Passes 1–4:** columns `20, 21, 22, 23` — one latent slot per pass, each
  receiving `h_{col-1}` from the previous pass.
- **Pass 5:** columns `[24, 36)` — `<eot>`, remaining text steps, and the
  answer, in bulk.

---

## 2. Prove `<latent>` is overwritten while `<pause>` is read

Add a large random vector to the placeholder token's embedding row and compare
the resulting hidden states before and after:

```python
torch.manual_seed(42)
noise = torch.randn(32) * 10.0

for arm, slot_id in (("coconut", ids.latent), ("pause", ids.pause)):
    m = build_tiny_model(tok, arm=arm, n_layer=2, n_embd=32, seed=0)
    m.eval()
    s = CurriculumSpec(arm=arm, stage=2, thoughts_per_step=2, max_stage=3)
    b = collate(
        [assemble(pre_encode(e, tok), s, ids) for e in arith],
        ids.pad,
        align_latents=True,
    )
    out1 = m(b, compute_loss=False)
    with torch.no_grad():
        m.get_input_embeddings().weight[slot_id] += noise
    out2 = m(b, compute_loss=False)
    h_diff = (out1.hidden - out2.hidden).abs().max().item()
    print(f"{arm:<8} fwd_passes={out1.n_forward_passes}  max_hidden_diff={h_diff:.2e}")
```

Real output:

```text
coconut  fwd_passes=6  max_hidden_diff=0.00e+00
pause    fwd_passes=1  max_hidden_diff=3.51e+00
```

Two things jump out of those two lines:

1. For `coconut`, `max_hidden_diff` is literally `0.00e+00`: the `<latent>`
   embedding row is never used at any latent column because `CoconutLM`
   overwrites it with `h_{t-1}`.
2. For `pause`, `fwd_passes=1` (one bulk pass — no sequential loop) and
   `max_hidden_diff=3.51`: the `<pause>` embedding row *is* the input at those
   slots, and learning it is the entire pause-token control.

!!! note "Why we compare `hidden` instead of `loss`"
    In GPT-2 the input embedding matrix and the LM head are weight-tied.
    Perturbing a row of `wte` also changes that token's output logit in the
    softmax denominator, which shifts cross-entropy even when the hidden states
    entering the LM head are bit-identical. Comparing `out.hidden` isolates the
    forward trunk cleanly.
