# Running on a GPU cluster

The full 32-run experiment (24 GPT-2 runs across 3 seeds + 8 Qwen2.5-0.5B runs)
was trained on a SLURM `gpu` partition with single NVIDIA A40 (46 GB) GPUs.
The scripts under `scripts/` encode the cluster conventions used in this
project; adapt the `#SBATCH` headers in `scripts/slurm_run.sh` for your own
site.

---

## 1. Pre-fetch on a login node

If your compute nodes have no outbound internet access, run `scripts/prefetch.py`
once from the login node so both datasets (`data/`) and the Hugging Face model
snapshots (`~/.cache/huggingface`) sit on shared storage:

```bash
.venv/bin/python scripts/prefetch.py
.venv/bin/python scripts/prefetch.py --base-model Qwen/Qwen2.5-0.5B
```

`latentreason/models/build.py` resolves hub IDs to their local snapshot
directory via `snapshot_download(..., local_files_only=True)` before calling
`AutoTokenizer.from_pretrained`, avoiding offline `model_info()` failures in
`transformers==4.57.3`.

---

## 2. Submit the matrix

`scripts/submit_matrix.sh` submits 8 independent jobs
(`{cot, nocot, coconut, pause} × {gsm8k, prosqa}`) for one seed:

```bash
# Inspect exact sbatch commands first
./scripts/submit_matrix.sh --dry-run

# GPT-2 (124M): 3 seeds
./scripts/submit_matrix.sh --seed 0
./scripts/submit_matrix.sh --seed 1
./scripts/submit_matrix.sh --seed 2

# Qwen2.5-0.5B (494M): identical recipe, smaller micro-batch + grad accum
./scripts/submit_matrix.sh --model qwen --seed 0
```

Per-model batching in `scripts/submit_matrix.sh` keeps the effective batch size
identical across scales:

| Model | LR | GSM8k batch × accum | ProsQA batch × accum |
| --- | --- | --- | --- |
| `gpt2` (124M) | `1e-4` | `64 × 1` (eff. 64) | `16 × 1` (eff. 16) |
| `Qwen/Qwen2.5-0.5B` (494M) | `1e-5` | `32 × 2` (eff. 64) | `8 × 2` (eff. 16) |

---

## 3. Re-score and render reports

Once the training jobs finish, re-score all saved checkpoints on the held-out
test splits and build the report:

```bash
sbatch --wrap=".venv/bin/python scripts/rescore_all.py --split test" \
  --partition=gpu --gres=gpu:a40:1 --cpus-per-task=4 --time=02:00:00

.venv/bin/python -m latentreason.report --results results --split test
```

## Cluster notes

- **Spool directory:** `sbatch` copies `scripts/slurm_run.sh` to a spool
  directory before execution, so the script uses `SLURM_SUBMIT_DIR` (falling
  back to `BASH_SOURCE` for interactive runs).
- **Offline flags:** `scripts/slurm_run.sh` exports `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` so missing cache entries fail immediately instead of
  hanging on network retries.
- **Site-specific defaults:** `scripts/slurm_run.sh` currently specifies
  `--partition=gpu`, `--gres=gpu:a40:1`, and `--nodelist=nedc_012`. Edit those
  three `#SBATCH` lines to match your cluster's partition and node names.
