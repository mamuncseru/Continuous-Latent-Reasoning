"""Command line entry point.

    python -m latentreason.run --arm coconut --dataset gsm8k --train-size 50000
    python -m latentreason.run --config results/foo/config.json
    python -m latentreason.run --print-config --arm pause > cfg.json

Flags override whatever `--config` supplies, so a saved run can be re-run with
one knob changed without hand-editing JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ARMS, DATASETS, SYNTHETIC_DATASETS, ExperimentConfig
from .experiment import run_experiment

# Per-dataset defaults measured from the real data (see ROADMAP). Anything the
# user passes explicitly wins over these.
DATASET_DEFAULTS = {
    "gsm8k": {"max_length": 256, "thoughts_per_step": 2, "eval_split": "valid"},
    "prosqa": {"max_length": 640, "thoughts_per_step": 1, "eval_split": "valid"},
    "synthetic_arithmetic": {"max_length": 128, "thoughts_per_step": 2,
                             "eval_split": "valid"},
    "synthetic_graph": {"max_length": 256, "thoughts_per_step": 1,
                        "eval_split": "valid"},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="latentreason.run")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--output-dir")

    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--dataset", choices=DATASETS + SYNTHETIC_DATASETS)
    parser.add_argument("--base-model")
    parser.add_argument("--thoughts-per-step", type=int)
    parser.add_argument(
        "--feedback-transform", choices=("identity", "rescale", "linear")
    )
    parser.add_argument("--detach-feedback", action="store_true")

    parser.add_argument("--train-size", type=int)
    parser.add_argument("--eval-size", type=int)
    parser.add_argument("--eval-split")
    parser.add_argument("--max-length", type=int)

    parser.add_argument("--max-stage", type=int)
    parser.add_argument("--epochs-per-stage", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum-steps", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--stage-mix-prob", type=float)
    parser.add_argument("--max-steps-per-stage", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16", "none"))

    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--k-sweep", action="store_true")

    parser.add_argument("--device")
    parser.add_argument("--tiny", action="store_true",
                        help="use a miniature randomly-initialised model (smoke tests)")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--print-config", action="store_true",
                        help="write the resolved config to stdout and exit")
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    cfg = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()

    dataset = args.dataset or cfg.data.name
    defaults = DATASET_DEFAULTS.get(dataset, {})
    cfg.data.name = dataset
    if args.dataset and not args.config:
        cfg.data.max_length = defaults["max_length"]
        cfg.data.eval_split = defaults["eval_split"]
        cfg.model.thoughts_per_step = defaults["thoughts_per_step"]

    simple = {
        "run_id": (cfg, "run_id"),
        "output_dir": (cfg, "output_dir"),
        "arm": (cfg.model, "arm"),
        "base_model": (cfg.model, "base_model"),
        "thoughts_per_step": (cfg.model, "thoughts_per_step"),
        "feedback_transform": (cfg.model, "feedback_transform"),
        "train_size": (cfg.data, "train_size"),
        "eval_size": (cfg.data, "eval_size"),
        "eval_split": (cfg.data, "eval_split"),
        "max_length": (cfg.data, "max_length"),
        "max_stage": (cfg.train, "max_stage"),
        "epochs_per_stage": (cfg.train, "epochs_per_stage"),
        "batch_size": (cfg.train, "batch_size"),
        "grad_accum_steps": (cfg.train, "grad_accum_steps"),
        "lr": (cfg.train, "lr"),
        "stage_mix_prob": (cfg.train, "stage_mix_prob"),
        "max_steps_per_stage": (cfg.train, "max_steps_per_stage"),
        "seed": (cfg.train, "seed"),
        "eval_batch_size": (cfg.eval, "batch_size"),
        "max_new_tokens": (cfg.eval, "max_new_tokens"),
    }
    for flag, (target, attribute) in simple.items():
        value = getattr(args, flag, None)
        if value is not None:
            setattr(target, attribute, value)

    if args.amp_dtype is not None:
        cfg.train.amp_dtype = None if args.amp_dtype == "none" else args.amp_dtype
    if args.detach_feedback:
        cfg.model.detach_feedback = True
    if args.k_sweep:
        cfg.eval.k_sweep = True
    if args.seed is not None:
        cfg.data.seed = args.seed
        cfg.eval.seed = args.seed

    if not args.run_id and not args.config:
        cfg.run_id = f"{cfg.data.name}-{cfg.model.arm}-seed{cfg.train.seed}"
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)

    if args.print_config:
        json.dump(cfg.to_dict(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    metrics = run_experiment(
        cfg, device=args.device, tiny=args.tiny,
        save_checkpoint=args.save_checkpoint,
    )
    final = metrics["final"]
    print(
        f"[{cfg.run_id}] arm={cfg.model.arm} dataset={cfg.data.name}  "
        f"accuracy={final['accuracy']:.3f}  "
        f"tokens={final['mean_tokens_emitted']:.1f}  "
        f"latent={final['mean_latent_steps']:.1f}  "
        f"train={metrics['train_seconds'] / 60:.1f}min"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
