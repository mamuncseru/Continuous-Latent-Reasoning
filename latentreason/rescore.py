"""Re-evaluate a saved checkpoint without retraining it.

    python -m latentreason.rescore results/prosqa-coconut-seed0 --split test
    python -m latentreason.rescore results/gsm8k-coconut-seed0 --k 4

Training a run costs an hour of A40 time; scoring it costs seconds. Anything
that only changes the *evaluation* — a different split, a larger sample, a
different K, a longer decode budget — should come from here rather than from a
rerun. (The first matrix in this project was trained without checkpoints and
had to be repeated in full to fix one decode-budget mistake.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import ExperimentConfig
from .evaluate import evaluate
from .experiment import load_split
from .models import build_model, build_tokenizer


def load_run(run_dir: str | Path) -> tuple[ExperimentConfig, object, object]:
    """Rebuild the config, tokenizer and trained model from a run directory."""
    run_dir = Path(run_dir)
    checkpoint = run_dir / "checkpoint"
    if not (checkpoint / "model.pt").exists():
        raise SystemExit(
            f"{run_dir} has no checkpoint/model.pt — it was trained before "
            "--save-checkpoint, and can only be re-scored by retraining"
        )

    cfg = ExperimentConfig.load(run_dir / "config.json")
    tokenizer = build_tokenizer(cfg.model.base_model)

    architecture = checkpoint / "model_config.json"
    if architecture.exists():
        # Rebuild the exact architecture that was trained, rather than assume
        # the stock one for `base_model`.
        from transformers import AutoConfig, AutoModelForCausalLM

        from .models import CoconutLM

        base = AutoModelForCausalLM.from_config(
            AutoConfig.from_pretrained(architecture)
        )
        model = CoconutLM(
            base,
            arm=cfg.model.arm,
            detach_feedback=cfg.model.detach_feedback,
            feedback_transform=cfg.model.feedback_transform,
        )
    else:
        # Checkpoints written before the architecture was saved; correct as
        # long as the run used the stock base model, which the real runs do.
        model = build_model(cfg.model, tokenizer)

    state = torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return cfg, tokenizer, model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="latentreason.rescore")
    parser.add_argument("run_dir")
    parser.add_argument("--split", default=None, help="default: the run's own")
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--k", type=int, default=None,
                        help="latent steps; given as a curriculum stage")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None, help="write metrics JSON here")
    args = parser.parse_args(argv)

    cfg, tokenizer, model = load_run(args.run_dir)
    if args.split:
        cfg.data.eval_split = args.split
    if args.size is not None:
        cfg.data.eval_size = args.size
    if args.max_new_tokens is not None:
        cfg.eval.max_new_tokens = args.max_new_tokens

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    examples = load_split(cfg, cfg.data.eval_split)
    report = evaluate(cfg, model, tokenizer, examples, stage=args.k, device=device)
    summary = {"run_dir": str(args.run_dir), "split": cfg.data.eval_split,
               "stage": args.k, **report.summary()}

    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
