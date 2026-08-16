"""Re-score every checkpointed run on a split, and fold it into metrics.json.

    .venv/bin/python scripts/rescore_all.py --split test

Training the matrix costs GPU-hours; scoring it costs seconds. The test splits
are larger than valid (GSM8k 1301 vs 494, ProsQA 500 vs 300), so scoring there
tightens every confidence interval without touching a single trained weight.

The result is written into each run's `metrics.json` under `test` rather than
replacing `final`, so the validation numbers a run was reported with stay
exactly where they were.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from latentreason.evaluate import evaluate  # noqa: E402
from latentreason.experiment import load_split  # noqa: E402
from latentreason.rescore import load_run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--split", default="test")
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runs = sorted(Path(args.results).glob("*/metrics.json"))
    print(f"re-scoring {len(runs)} runs on '{args.split}' ({device})")

    for path in runs:
        run_dir = path.parent
        if not (run_dir / "checkpoint" / "model.pt").exists():
            print(f"  {run_dir.name:32} skipped (no checkpoint)")
            continue

        started = time.time()
        cfg, tokenizer, model = load_run(run_dir)
        cfg.data.eval_split = args.split
        cfg.data.eval_size = args.size
        model.to(device)

        examples = load_split(cfg, args.split)
        report = evaluate(cfg, model, tokenizer, examples, device=device,
                          keep_generations=True)

        metrics = json.loads(path.read_text())
        metrics[args.split] = report.summary()
        path.write_text(json.dumps(metrics, indent=2) + "\n")
        with (run_dir / f"generations-{args.split}.jsonl").open("w") as fh:
            for record in report.generations:
                fh.write(json.dumps(record) + "\n")

        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"  {run_dir.name:32} n={report.n:5d} "
              f"acc={report.accuracy:.3f} tokens={report.mean_tokens_emitted:5.1f} "
              f"({time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
