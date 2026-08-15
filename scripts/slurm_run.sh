#!/bin/bash
# Submit one latentreason run to the GPU partition.
#
#   sbatch scripts/slurm_run.sh --arm coconut --dataset gsm8k --train-size 50000
#
# Everything after the script name is passed straight to `python -m
# latentreason.run`.
#
# Two cluster facts this encodes, both learned the hard way:
#   * compute nodes have no outbound network, so HF must run offline and the
#     model/tokenizer must already be in the shared ~/.cache/huggingface;
#   * /tmp is node-local, so the job's files must live under /home.
#
#SBATCH --job-name=latentreason
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --nodelist=nedc_012
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.out

set -euo pipefail

# sbatch copies this script into a spool directory before running it, so
# BASH_SOURCE points at the copy, not at the repo. SLURM_SUBMIT_DIR is the
# directory sbatch was invoked from; fall back to BASH_SOURCE when the script
# is run directly (srun, or by hand).
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  PROJECT_DIR="$SLURM_SUBMIT_DIR"
else
  PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "$PROJECT_DIR"
mkdir -p slurm_logs

# No egress on the compute nodes; fail loudly rather than hang on retries.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "host=$(hostname) job=${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

exec .venv/bin/python -m latentreason.run "$@"
