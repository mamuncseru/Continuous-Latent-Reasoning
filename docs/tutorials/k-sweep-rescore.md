# 04 · K-sweeps & rescoring checkpoints

Training a full matrix takes GPU-hours; re-scoring a saved checkpoint on a
different split, a different `K`, or a longer `--max-new-tokens` budget takes
seconds. This tutorial demonstrates the CLI workflow on CPU using `--tiny`.

---

## 1. Inspect a resolved configuration

Use `--print-config` to see the exact `ExperimentConfig` JSON that a CLI
invocation resolves to, including per-dataset defaults (`max_length=640`,
`thoughts_per_step=1` for ProsQA):

```bash
.venv/bin/python -m latentreason.run --print-config --arm coconut --dataset prosqa --k-sweep
```

Real output (first 25 lines):

```json
{
  "run_id": "prosqa-coconut-seed0",
  "data": {
    "name": "prosqa",
    "train_size": null,
    "eval_size": 200,
    "eval_split": "valid",
    "max_length": 640,
    "seed": 0
  },
  "model": {
    "base_model": "gpt2",
    "arm": "coconut",
    "thoughts_per_step": 1,
    "max_latent_steps": null,
    "dtype": "float32",
    "gradient_checkpointing": false,
    "feedback_transform": "identity",
    "detach_feedback": false
  },
  "train": {
    "max_stage": 6,
    "epochs_per_stage": 3,
```

You can redirect this JSON to a file and later pass `--config cfg.json` with
any individual CLI flag overridden.

---

## 2. Run a tiny K-sweep with checkpointing

Pass `--k-sweep` and `--save-checkpoint` to `latentreason.run`:

```bash
.venv/bin/python -m latentreason.run \
  --arm coconut \
  --dataset synthetic_arithmetic \
  --train-size 32 --eval-size 16 \
  --max-stage 2 --epochs-per-stage 2 --batch-size 16 \
  --amp-dtype none --device cpu --tiny \
  --k-sweep --save-checkpoint \
  --output-dir /tmp/lr_tut04 --run-id demo-k
```

Real output:

```text
[demo-k] arm=coconut dataset=synthetic_arithmetic  accuracy=0.000  tokens=64.0  latent=4.0  train=0.0min
```

The run directory `/tmp/lr_tut04/demo-k/` now contains `config.json`,
`metrics.json` (including the `k_sweep` array across stages `0, 1, 2`),
`generations.jsonl`, `train_log.jsonl`, and `checkpoint/model.pt`.

---

## 3. Re-score the checkpoint at a different `K`

`latentreason.rescore` reloads the exact architecture and weights from
`checkpoint/` and evaluates at any `--split`, `--size`, `--k` (given as a
curriculum stage), or `--max-new-tokens`:

```bash
.venv/bin/python -m latentreason.rescore /tmp/lr_tut04/demo-k --k 1 --device cpu
```

Real output:

```json
{
  "run_dir": "/tmp/lr_tut04/demo-k",
  "split": "valid",
  "stage": 1,
  "n": 16,
  "accuracy": 0.0,
  "mean_tokens_emitted": 64.0,
  "mean_latent_steps": 2.0,
  "mean_forward_passes": 68.0,
  "seconds_per_example": 0.010982829611748457,
  "truncated_fraction": 1.0,
  "wrong_branch_fraction": null
}
```

Notice `mean_latent_steps` dropped from `4.0` (stage 2) to `2.0` (stage 1)
without touching a single weight. For full real runs, `scripts/rescore_all.py`
applies the same loader across an entire `results/` directory to score every
checkpoint on the held-out `test` split.
