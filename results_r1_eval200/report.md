# Continuous-latent reasoning vs. chain-of-thought

Base model: `gpt2`. 1 runs across 1 datasets.

| arm | what it emits before the answer |
| --- | --- |
| `cot` | chain-of-thought in tokens |
| `nocot` | answer only (floor) |
| `coconut` | K continuous thoughts |
| `pause` | K filler tokens (control) |

## gsm8k

| arm | accuracy | tokens emitted | latent steps | fwd passes | s/example |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nocot` — answer only (floor) | 0.065 | 2.3 | 0 | 5.2 | 0.003 |


## Figures

![accuracy](figures/accuracy.png)

![tradeoff](figures/tradeoff.png)

![curriculum](figures/curriculum.png)
