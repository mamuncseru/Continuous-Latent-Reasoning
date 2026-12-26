# 03 · Offline four-arm demo

This tutorial runs `examples/offline_demo.py`, which exercises the entire
training, curriculum, decoding, and accounting pipeline on CPU in about a
minute with no network access.

---

## Run the demo

```bash
.venv/bin/python examples/offline_demo.py
```

Real output on CPU:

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

tokens out  = tokens a user would see (excludes EOS).
latent      = forward passes that emitted nothing.
fwd passes  = total compute, latent + decode.
```

---

## Reading the table

1. **Equalised epoch budget.** The demo sets `max_stage=2` and
   `epochs_per_stage=30`. Both `coconut` and `pause` train for 30 epochs at
   each of stages 0, 1, and 2 (90 epochs total). `cot` and `nocot` receive the
   same 90 epochs in their single stage.
2. **Tokens emitted vs. forward passes.**
   - `cot` emits **23.6** visible tokens because it must write every
     `<<a+b=c>>` step before `### {answer}`.
   - `coconut` and `pause` emit **2.3** visible tokens (`### {answer}` only).
   - `coconut` spends **7.0** forward passes (prefix + 2 latent passes + `<eot>`
     + decode steps), whereas `pause` spends **4.0** (one bulk pass for the
     entire prompt including its 2 `<pause>` tokens, plus decode steps).
3. **Why `nocot` scores 1.00 here.** The demo trains a 2-layer model
   (`n_embd=96`) on 32 examples and evaluates on the training split so it
   finishes in under a minute. At that capacity, memorising a 2-token answer is
   easier than memorising a 24-token chain. Use the demo to verify the pipeline
   and token accounting; see [Results](../results.md) for held-out
   generalisation on GPT-2 and Qwen2.5-0.5B.
