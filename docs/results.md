# Results

Every number below comes from 32 trained runs (24 on **GPT-2 124M**, 3 seeds
per cell; 8 on **Qwen2.5-0.5B 494M**, 1 seed per cell) scored on the held-out
**test** splits (GSM8k-Aug `n = 1301`, ProsQA `n = 500`). For the full
narrative analysis and error inspection, see [Findings & caveats](findings.md).

<div class="ag-verdict" markdown>

**Verdict.** Continuous-latent reasoning **helps on search and hurts on
calculation**, and the pause-token control changes the mechanism story. On
ProsQA (GPT-2), `coconut` beats `cot` by ~10 points at 5.7× fewer tokens — but
static `<pause>` tokens match `coconut` (91.7% vs. 90.6%) at 60% of the forward
passes, showing the large search win comes from the curriculum and reserved
slots rather than continuous feedback. At 4× scale (Qwen2.5-0.5B), the
arithmetic gap widens (`cot` 0.481 vs. `coconut` 0.137, level with `nocot`
0.147) while ProsQA saturates (1.000 / 0.998).

</div>

---

## Headline comparison (GPT-2 124M vs. Qwen2.5-0.5B)

GPT-2 numbers are 3-seed means with observed min–max ranges; Qwen2.5-0.5B is
1 seed with the identical training recipe (50,000 GSM8k-Aug / 17,886 ProsQA,
3 epochs per stage, matched effective batch; only LR `1e-4 → 1e-5` and
micro-batch adjusted for VRAM).

=== "GPT-2 (124M, 3 seeds)"

    **GSM8k-Aug** (`n = 1301` test)

    | Arm | Accuracy (mean, range) | Tokens emitted | Latent steps | Fwd passes |
    | --- | ---: | ---: | ---: | ---: |
    | `cot` | **0.216** (0.212–0.220) | 27.7 (27.6–27.8) | 0 | 66.2 |
    | `coconut` | 0.087 (0.081–0.091) | 2.3 (2.3–2.3) | 12 | 18.3 |
    | `pause` | 0.075 (0.069–0.084) | 2.3 (2.3–2.3) | 12 | 5.3 |
    | `nocot` | 0.059 (0.051–0.066) | 2.3 (2.3–2.4) | 0 | 7.3 |

    **ProsQA** (`n = 500` test)

    | Arm | Accuracy (mean, range) | Tokens emitted | Latent steps | Fwd passes |
    | --- | ---: | ---: | ---: | ---: |
    | `pause` | **0.917** (0.910–0.926) | 8.2 (8.2–8.2) | 6 | 10.4 |
    | `coconut` | 0.906 (0.874–0.930) | 8.2 (8.2–8.2) | 6 | 17.4 |
    | `cot` | 0.803 (0.788–0.814) | 46.7 (45.2–48.0) | 0 | 94.2 |
    | `nocot` | 0.764 (0.760–0.768) | 8.2 (8.2–8.2) | 0 | 10.4 |

=== "Qwen2.5-0.5B (494M, 1 seed)"

    **GSM8k-Aug** (`n = 1301` test)

    | Arm | Accuracy | Tokens emitted | Latent steps | Fwd passes |
    | --- | ---: | ---: | ---: | ---: |
    | `cot` | **0.481** | 39.7 | 0 | 93.5 |
    | `nocot` | 0.147 | 4.5 | 0 | 8.8 |
    | `pause` | 0.144 | 4.5 | 12 | 8.7 |
    | `coconut` | 0.137 | 4.5 | 12 | 21.8 |

    **ProsQA** (`n = 500` test)

    | Arm | Accuracy | Tokens emitted | Latent steps | Fwd passes |
    | --- | ---: | ---: | ---: | ---: |
    | `coconut` | **1.000** | 7.7 | 6 | 16.8 |
    | `pause` | 0.998 | 7.7 | 6 | 9.8 |
    | `cot` | 0.978 | 41.9 | 0 | 86.0 |
    | `nocot` | 0.904 | 7.7 | 0 | 9.8 |

### Accuracy by arm

=== "GPT-2 (124M)"

    ![Accuracy GPT-2](assets/figures/accuracy-gpt2.png#only-light)
    ![Accuracy GPT-2 dark](assets/figures/accuracy-gpt2-dark.png#only-dark)

=== "Qwen2.5-0.5B (494M)"

    ![Accuracy Qwen2.5-0.5B](assets/figures/accuracy-qwen2.5-0.5b.png#only-light)
    ![Accuracy Qwen2.5-0.5B dark](assets/figures/accuracy-qwen2.5-0.5b-dark.png#only-dark)

### Accuracy vs. tokens emitted

=== "GPT-2 (124M)"

    ![Tradeoff GPT-2](assets/figures/tradeoff-gpt2.png#only-light)
    ![Tradeoff GPT-2 dark](assets/figures/tradeoff-gpt2-dark.png#only-dark)

=== "Qwen2.5-0.5B (494M)"

    ![Tradeoff Qwen2.5-0.5B](assets/figures/tradeoff-qwen2.5-0.5b.png#only-light)
    ![Tradeoff Qwen2.5-0.5B dark](assets/figures/tradeoff-qwen2.5-0.5b-dark.png#only-dark)

---

## Reasoning depth breakdown

Splitting GPT-2's 3-seed test predictions by how many reasoning steps each
problem requires shows the mechanism directly.

**ProsQA — accuracy by hop count (GPT-2, 3 seeds pooled)**

| Arm | 3 hops | 4 hops | 5 hops | Δ(5 − 3) |
| --- | ---: | ---: | ---: | ---: |
| `cot` | 0.901 | 0.790 | **0.614** | **−0.287** |
| `coconut` | 0.875 | 0.919 | **0.947** | **+0.072** |
| `pause` | 0.909 | 0.914 | 0.932 | +0.023 |
| `nocot` | 0.752 | 0.774 | 0.763 | +0.011 |

**GSM8k-Aug — accuracy by chain length (GPT-2, 3 seeds pooled)**

| Arm | 1 step | 2 steps | 3 steps | 4 steps | 5 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cot` | 0.231 | **0.373** | 0.223 | 0.134 | 0.080 |
| `coconut` | 0.077 | 0.153 | 0.069 | 0.054 | 0.068 |
| `pause` | 0.087 | 0.142 | 0.058 | 0.041 | 0.051 |
| `nocot` | 0.056 | 0.103 | 0.056 | 0.034 | 0.036 |

=== "GPT-2 (124M)"

    ![Depth GPT-2](assets/figures/depth-gpt2.png#only-light)
    ![Depth GPT-2 dark](assets/figures/depth-gpt2-dark.png#only-dark)

=== "Qwen2.5-0.5B (494M)"

    ![Depth Qwen2.5-0.5B](assets/figures/depth-qwen2.5-0.5b.png#only-light)
    ![Depth Qwen2.5-0.5B dark](assets/figures/depth-qwen2.5-0.5b-dark.png#only-dark)

---

## K sweep: does varying `K` at inference matter?

Varying `K` on the same trained checkpoint separates continuous feedback from
static filler on GPT-2 GSM8k: `coconut` climbs and holds through `K = 12`,
while `pause` peaks at `K = 4` and decays. On ProsQA, both models answer
nearly as well at `K = 0` as at `K = 6`.

**GPT-2 GSM8k-Aug K sweep (validation, seed 0)**

| K | `coconut` | `pause` |
| ---: | ---: | ---: |
| 0 | 0.055 | 0.051 |
| 2 | 0.073 | 0.067 |
| 4 | **0.091** | **0.077** |
| 6 | 0.085 | 0.067 |
| 8 | 0.087 | 0.057 |
| 10 | 0.085 | 0.057 |
| 12 | 0.089 | 0.059 |

=== "GPT-2 (124M)"

    ![K sweep GPT-2](assets/figures/k-sweep-gpt2.png#only-light)
    ![K sweep GPT-2 dark](assets/figures/k-sweep-gpt2-dark.png#only-dark)

=== "Qwen2.5-0.5B (494M)"

    ![K sweep Qwen2.5-0.5B](assets/figures/k-sweep-qwen2.5-0.5b.png#only-light)
    ![K sweep Qwen2.5-0.5B dark](assets/figures/k-sweep-qwen2.5-0.5b-dark.png#only-dark)

---

## Curriculum trajectory

Accuracy measured at the end of each curriculum stage as reasoning steps are
progressively replaced by latent slots:

=== "GPT-2 (124M)"

    ![Curriculum GPT-2](assets/figures/curriculum-gpt2.png#only-light)
    ![Curriculum GPT-2 dark](assets/figures/curriculum-gpt2-dark.png#only-dark)

=== "Qwen2.5-0.5B (494M)"

    ![Curriculum Qwen2.5-0.5B](assets/figures/curriculum-qwen2.5-0.5b.png#only-light)
    ![Curriculum Qwen2.5-0.5B dark](assets/figures/curriculum-qwen2.5-0.5b-dark.png#only-dark)

---

## Caveats

- **50k of GSM8k-Aug's 385k** training rows were used so all 32 runs fit a
  practical GPU budget; absolute GSM8k accuracies sit below published full-data
  Coconut numbers.
- **ProsQA is a two-way choice** (0.50 is chance) and saturates on Qwen2.5-0.5B
  (`nocot` 0.904, `cot` 0.978, `coconut` 1.000). Testing the search half at
  scale requires deeper graphs and more distractors.
- **Greedy decoding only.** Sampling and self-consistency (which specifically
  help CoT) were not tested.
- **Cross-model token counts are not directly comparable.** Qwen2 tokenises
  digits individually (4.5 tokens per GSM8k answer vs. GPT-2's 2.3); compare
  ratios within a model.
- **Run-to-run variance on ProsQA** can reach ~5 points from float
  non-associativity in the multi-pass backward pass; single-seed ProsQA
  differences under 5 points are noise.
