#!/bin/bash
# Submit the arm x dataset matrix to SLURM.
#
#   scripts/submit_matrix.sh                 # the reduced-size matrix
#   scripts/submit_matrix.sh --full          # full GSM8k-Aug
#   scripts/submit_matrix.sh --dry-run       # print the commands only
#
# Eight jobs: {cot, nocot, coconut, pause} x {gsm8k, prosqa}. Each is
# independent, so they queue across whatever GPUs are free.

set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TRAIN_SIZE=50000     # reduced by default; --full uses everything
EPOCHS=3
EVAL_SIZE=494        # all of GSM8k-Aug valid; ProsQA valid is 300
# Must exceed the longest chain any arm needs to write. At 64, CoT on ProsQA
# was truncated on 13/200 examples, which depressed its accuracy and made the
# headline comparison unreadable. The latent arms emit <10 tokens regardless.
MAX_NEW_TOKENS=128
DRY_RUN=0
SEED=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full)     TRAIN_SIZE=0; shift ;;
    --dry-run)  DRY_RUN=1; shift ;;
    --seed)     SEED="$2"; shift 2 ;;
    --epochs)   EPOCHS="$2"; shift 2 ;;
    --train-size) TRAIN_SIZE="$2"; shift 2 ;;
    --eval-size)  EVAL_SIZE="$2"; shift 2 ;;
    --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    *) echo "unknown flag: $1" >&2; exit 2 ;;
  esac
done

mkdir -p slurm_logs

for dataset in gsm8k prosqa; do
  # ProsQA has 17,886 training examples; asking for more is a no-op but the
  # batch size differs because its questions are ~6x longer than GSM8k's.
  if [[ "$dataset" == "prosqa" ]]; then
    BATCH=16; EVAL_BATCH=32
  else
    BATCH=64; EVAL_BATCH=64
  fi

  for arm in cot nocot coconut pause; do
    args=(
      --arm "$arm" --dataset "$dataset"
      --run-id "${dataset}-${arm}-seed${SEED}"
      --epochs-per-stage "$EPOCHS"
      --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH"
      --eval-size "$EVAL_SIZE" --max-new-tokens "$MAX_NEW_TOKENS"
      --seed "$SEED" --k-sweep
      # Without a checkpoint the only way to re-score a run -- on a bigger
      # eval set, or on test rather than valid -- is to train it again.
      --save-checkpoint
    )
    [[ "$TRAIN_SIZE" -gt 0 ]] && args+=(--train-size "$TRAIN_SIZE")

    if [[ "$DRY_RUN" == "1" ]]; then
      echo "sbatch scripts/slurm_run.sh ${args[*]}"
    else
      sbatch --job-name="lr-${dataset}-${arm}" scripts/slurm_run.sh "${args[@]}"
    fi
  done
done
