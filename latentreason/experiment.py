"""One config in, one results directory out.

A run directory is self-describing — it holds the exact config that produced
it, the training log, the metrics, and every generation — so a result can be
audited or re-run months later without reconstructing what the flags were.
"""

from __future__ import annotations

import json
import platform
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import torch

from .config import ExperimentConfig
from .curriculum import eval_latent_steps, stage_schedule
from .data import ReasoningExample, load_dataset, synthetic_arithmetic, synthetic_graph
from .evaluate import EvalReport, evaluate
from .models import build_model, build_tiny_model, build_tokenizer
from .train import CurriculumTrainer, set_seed


# Distinct seeds per split. Deliberately a fixed table rather than
# `hash(split)`: Python randomises string hashing per process, which would make
# the synthetic splits differ between runs of the same config.
_SPLIT_SEED_OFFSET = {"train": 0, "valid": 977, "test": 1861}


def load_split(cfg: ExperimentConfig, split: str) -> list[ReasoningExample]:
    """Load a split, honouring the configured size caps.

    The synthetic names are accepted here so the offline demo and the SLURM
    path run through exactly the same entry point.
    """
    name = cfg.data.name
    limit = cfg.data.train_size if split == "train" else cfg.data.eval_size
    seed = cfg.data.seed + _SPLIT_SEED_OFFSET.get(split, 0)

    if name == "synthetic_arithmetic":
        return synthetic_arithmetic(limit or 256, seed=seed)
    if name == "synthetic_graph":
        return synthetic_graph(limit or 256, seed=seed)

    examples = load_dataset(name, split, limit=limit)
    if limit is not None and len(examples) > limit:
        examples = examples[:limit]
    return examples


def _environment() -> dict:
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "host": platform.node(),
    }


def run_experiment(
    cfg: ExperimentConfig,
    *,
    device: str | None = None,
    tiny: bool = False,
    tiny_n_embd: int = 64,
    save_checkpoint: bool = False,
) -> dict:
    """Train one arm and evaluate it, writing everything under `cfg.run_dir`."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(run_dir / "config.json")

    set_seed(cfg.train.seed)
    tokenizer = build_tokenizer(cfg.model.base_model)
    model = (
        build_tiny_model(
            tokenizer, arm=cfg.model.arm, seed=cfg.train.seed, n_embd=tiny_n_embd
        )
        if tiny
        else build_model(cfg.model, tokenizer)
    )

    train_examples = load_split(cfg, "train")
    eval_examples = load_split(cfg, cfg.data.eval_split)

    # Per-stage accuracy, not just loss: the curriculum's whole story is how
    # accuracy holds up (or does not) as reasoning moves out of tokens.
    stage_probes: list[dict] = []

    def probe(stage: int, current) -> dict:
        if not cfg.train.eval_every_stage:
            return {}
        report = evaluate(
            cfg, current, tokenizer, eval_examples[: min(len(eval_examples), 200)],
            stage=stage, device=device, keep_generations=False,
        )
        current.train()
        record = {"stage": stage, **report.summary()}
        stage_probes.append(record)
        return {"accuracy": report.accuracy,
                "mean_tokens_emitted": report.mean_tokens_emitted}

    trainer = CurriculumTrainer(
        cfg, model, tokenizer, train_examples,
        eval_examples=eval_examples[:200],
        device=device,
        log_path=run_dir / "train_log.jsonl",
        on_stage_end=probe,
    )

    started = time.time()
    train_report = trainer.train()
    train_seconds = time.time() - started

    final = evaluate(cfg, model, tokenizer, eval_examples, device=device)

    sweep: list[dict] = []
    if cfg.eval.k_sweep and cfg.model.arm in ("coconut", "pause"):
        for stage in stage_schedule(cfg):
            report = evaluate(
                cfg, model, tokenizer, eval_examples, stage=stage, device=device,
                keep_generations=False,
            )
            sweep.append({"stage": stage, "k": eval_latent_steps(cfg, stage),
                          **report.summary()})

    metrics = {
        "run_id": cfg.run_id,
        "arm": cfg.model.arm,
        "dataset": cfg.data.name,
        "base_model": cfg.model.base_model,
        "n_train": len(train_examples),
        "n_eval": len(eval_examples),
        "train_seconds": train_seconds,
        "final": final.summary(),
        "per_stage": stage_probes,
        "k_sweep": sweep,
        "train_report": train_report.to_dict(),
        "environment": _environment(),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with (run_dir / "generations.jsonl").open("w") as fh:
        for record in final.generations:
            fh.write(json.dumps(record) + "\n")
    if save_checkpoint:
        trainer.save(run_dir / "checkpoint")

    return metrics
