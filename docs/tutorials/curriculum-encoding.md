# 02 · Curriculum encoding & batching

This tutorial inspects the two synthetic dataset mirrors, walks an example
through curriculum stages `0 → 3`, and explains how `assemble()` and
`collate()` keep training and inference aligned.

---

## 1. Inspect the two synthetic dataset shapes

`latentreason/data/synthetic.py` mirrors both real datasets in miniature so
tests and tutorials never touch the network:

```python
from latentreason.data import synthetic_arithmetic, synthetic_graph

arith = synthetic_arithmetic(2, seed=0)
graph = synthetic_graph(2, seed=0)

print("=== synthetic_arithmetic[0] ===")
print("question:", arith[0].question)
print("steps:   ", arith[0].steps)
print("answer:  ", arith[0].answer)

print("\n=== synthetic_graph[0] ===")
print("question:", graph[0].question)
print("steps:   ", graph[0].steps)
print("answer:  ", graph[0].answer)
```

Real output:

```text
=== synthetic_arithmetic[0] ===
question: Start with 7 , then subtract 1 then subtract 5 then subtract 9 . What is the result ?
steps:    ('<<7-1=6>>', '<<6-5=1>>', '<<1-9=-8>>')
answer:   -8

=== synthetic_graph[0] ===
question: Every gerpus is a wumpus. Fae is a vompus. Every wumpus is a brimpus. Every brimpus is a timpus. Every wumpus is a dulpus. Every vompus is a gerpus. Every brimpus is a scrompus. Is Fae a florpus or scrompus?
steps:    ('Fae is a vompus.', 'Every vompus is a gerpus.', 'Every gerpus is a wumpus.', 'Every wumpus is a brimpus.', 'Every brimpus is a scrompus.')
answer:   Fae is a scrompus.
```

Both produce `ReasoningExample` records with a `question`, an explicit tuple of
atomic `steps`, and a final `answer`.

---

## 2. Walk an example across curriculum stages

`pre_encode()` tokenises the question, each step, and the answer once. Then
`assemble()` stitches the pieces for any stage `0 .. max_stage`:

```python
from latentreason.data import CurriculumSpec, SpecialIds, assemble, pre_encode
from latentreason.models import build_tokenizer

tok = build_tokenizer("gpt2")
ids = SpecialIds.from_tokenizer(tok)
pre = pre_encode(arith[0], tok)

for stage in range(4):
    spec = CurriculumSpec(
        arm="coconut",
        stage=stage,
        thoughts_per_step=2,
        max_stage=3,
        pad_latent_to_max=True,
    )
    enc = assemble(pre, spec, ids)
    n_sup = sum(1 for y in enc.labels if y != -100)
    print(
        f"stage {stage}: len={len(enc):3d}  n_latent={enc.n_latent:2d}  "
        f"supervised_tokens={n_sup:2d}  latent_pos={enc.latent_positions}"
    )
```

Real output:

```text
stage 0: len= 44  n_latent= 0  supervised_tokens=25  latent_pos=[]
stage 1: len= 41  n_latent= 2  supervised_tokens=18  latent_pos=[20, 21]
stage 2: len= 36  n_latent= 4  supervised_tokens=11  latent_pos=[20, 21, 22, 23]
stage 3: len= 31  n_latent= 6  supervised_tokens= 4  latent_pos=[20, 21, 22, 23, 24, 25]
```

Notice how:

- At **stage 0**, `n_latent=0` and all 25 tokens of the chain + answer are
  supervised (ordinary SFT).
- At **stages 1 and 2**, each replaced step removes ~7 text tokens from the
  supervised tail and inserts `thoughts_per_step = 2` masked latent slots
  bracketed by `<bot>` and `<eot>`.
- At **stage 3** (final stage), all 3 steps are internalised into 6 latent
  slots, leaving only 4 supervised tokens (`### -8<eos>`).

---

## 3. Why `align_latents=True` matters in training

`CoconutLM` walks column-by-column from `min(latent_start)` to
`max(latent_start + n_latent)`. If two questions in a batch differ in length by
50 tokens, an unaligned batch forces 50 extra sequential passes where only one
row is actually in a latent slot.

Passing `align_latents=True` to `collate()` left-pads shorter questions just
enough that every row's latent run starts at the same column (while computing
`position_ids` from `attention_mask.cumsum(dim=-1) - 1`, so position 0 still
lands on the first real token). On real GSM8k batches this cut sequential
passes from **67 down to 8** and step time from **1.93 s to 0.64 s**.
