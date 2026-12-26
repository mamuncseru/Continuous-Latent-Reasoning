# End-to-End Guide

The full experiment is a five-stage pipeline: prefetch datasets and base
weights, run the `4 arms × 2 datasets` training matrix (across seeds and base
models), re-score saved checkpoints on the larger held-out test splits, and
render the Markdown report with light and dark figures.

```mermaid
flowchart LR
  A["scripts/prefetch.py<br/>cache models + data"] --> B["latentreason.run<br/>4 arms × 2 datasets"]
  B --> C["results/&lt;run_id&gt;/<br/>config, metrics, ckpt"]
  C --> D["scripts/rescore_all.py<br/>held-out test splits"]
  D --> E["latentreason.report<br/>tables + figures"]
```

| Stage | Command | Output | Needs |
| --- | --- | --- | --- |
| Prefetch | `python scripts/prefetch.py [--base-model ...]` | `data/`, `~/.cache/huggingface` | Network, CPU |
| Single run | `python -m latentreason.run --arm ... --dataset ...` | `results/<run_id>/` | 1 GPU (or `--tiny --device cpu`) |
| Full matrix (SLURM) | `./scripts/submit_matrix.sh [--model qwen] [--seed N]` | 8 run dirs per seed | SLURM `gpu` partition |
| Test-split rescoring | `python scripts/rescore_all.py --split test` | Updates `metrics.json` + `generations-test.jsonl` | Saved checkpoints, GPU |
| Report & figures | `python -m latentreason.report --results results --split test` | `results/report.md`, `results/figures/*.png` | CPU, seconds |

---

## 1. Prefetch datasets and base models

Both datasets are fetched from the official paper repositories and cached once
under `data/` (override with `LATENTREASON_DATA_DIR`):

- **GSM8k-Aug** — 385,620 train / 494 valid / 1,301 test examples
  (`<<a*b=c>>` chains from Deng et al.'s implicit-CoT release).
- **ProsQA** — 17,886 train / 300 valid / 500 test examples (multi-hop DAG
  entailment from Hao et al.'s Coconut release).

```bash
.venv/bin/python scripts/prefetch.py
.venv/bin/python scripts/prefetch.py --base-model Qwen/Qwen2.5-0.5B
```

## 2. Train a single run

Every experiment is driven by `latentreason.run` and writes a self-describing
run directory:

```bash
.venv/bin/python -m latentreason.run \
  --arm coconut \
  --dataset prosqa \
  --epochs-per-stage 3 \
  --batch-size 16 \
  --eval-size 300 \
  --max-new-tokens 128 \
  --k-sweep \
  --save-checkpoint
```

Each run directory contains:

```text
results/prosqa-coconut-seed0/
├── config.json              exact ExperimentConfig, round-trippable via --config
├── metrics.json             final + per-stage + K sweep + test (after rescore) + env
├── generations.jsonl        validation predictions
├── generations-test.jsonl   test predictions (added by rescore_all.py)
├── train_log.jsonl          per-step and per-stage training loss
└── checkpoint/              model.pt + model_config.json (when --save-checkpoint)
```

To re-run a saved config with one flag changed:

```bash
.venv/bin/python -m latentreason.run --config results/prosqa-coconut-seed0/config.json --seed 1 --run-id prosqa-coconut-seed1
```

## 3. Submit the full matrix

`scripts/submit_matrix.sh` submits all 8 independent jobs
(`{cot, nocot, coconut, pause} × {gsm8k, prosqa}`) with matched effective batch
size, matched epoch budget, `--k-sweep`, and `--save-checkpoint`:

```bash
./scripts/submit_matrix.sh --dry-run            # inspect commands without submitting
./scripts/submit_matrix.sh --seed 0             # GPT-2 (124M), seed 0
./scripts/submit_matrix.sh --seed 1             # replication
./scripts/submit_matrix.sh --seed 2             # replication
./scripts/submit_matrix.sh --model qwen         # Qwen2.5-0.5B (494M), identical recipe
```

The 24 GPT-2 runs (3 seeds) and 8 Qwen2.5-0.5B runs (1 seed) make up the 32
runs analysed on the [Results](results.md) page. See the
[cluster guide](guides/cluster.md) for SLURM specifics.

## 4. Re-score checkpoints on the held-out test splits

Training runs evaluate on the validation split (GSM8k 494, ProsQA 300). After
training finishes, `scripts/rescore_all.py` loads every checkpoint and scores
it on the larger held-out test split (GSM8k 1,301, ProsQA 500) without
retraining:

```bash
.venv/bin/python scripts/rescore_all.py --split test
```

You can also re-score a single checkpoint at a specific curriculum stage
(`--k`), split, or decode budget:

```bash
.venv/bin/python -m latentreason.rescore results/gsm8k-coconut-seed0 --split test --k 2
```

## 5. Generate the report and figures

```bash
.venv/bin/python -m latentreason.report --results results --split test
```

`latentreason.report` groups runs by `base_model` (so GPT-2 and Qwen2.5-0.5B
are never averaged together), aggregates multi-seed runs as `mean (min–max)`,
and renders five figures per model in both light and dark themes:
`accuracy`, `tradeoff`, `depth`, `k-sweep`, and `curriculum`.
