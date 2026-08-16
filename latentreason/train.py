"""The multi-stage curriculum trainer.

Coconut is not trained by dropping a model into latent mode; it is walked
there. Stage 0 is ordinary chain-of-thought supervision. At stage `k` the first
`k` steps of every chain are replaced by `k × c` continuous thoughts and the
loss covers only what remains. By the final stage the chain is gone and the
answer is all that is supervised.

Why the ramp is necessary: a continuous thought receives no target of its own.
Its only gradient arrives from the answer tokens after `<eot>`, back through
the chain of latent passes. Ask an untrained model to bridge the whole chain at
once and there is no signal to bootstrap from — the curriculum keeps the gap
between "what the model can already do" and "what it must now do internally"
down to one reasoning step at a time.

Two details that are easy to get wrong and matter more than they look:

* **The optimizer is reset when the stage advances.** Each stage is a genuinely
  different objective; carrying Adam's moments across the discontinuity means
  the first steps of a new stage are taken with second-moment estimates
  calibrated to the old one.
* **Every arm gets the same total epochs.** See `curriculum.total_epochs` — a
  baseline that trains for a seventh as long would lose for reasons that have
  nothing to do with latent reasoning.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Sequence

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .config import ExperimentConfig
from .curriculum import epochs_at_stage, sample_stage, stage_schedule, train_spec
from .data import LatentBatch, PreEncoded, SpecialIds, assemble, collate, pre_encode
from .data.schema import ReasoningExample
from .models import CoconutLM

_AMP_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class StageReport:
    stage: int
    train_loss: float
    eval_loss: float | None = None
    seconds: float = 0.0
    steps: int = 0
    extra: dict = field(default_factory=dict)


@dataclass
class TrainReport:
    stages: list[StageReport] = field(default_factory=list)
    total_seconds: float = 0.0
    total_steps: int = 0

    def to_dict(self) -> dict:
        return {
            "stages": [asdict(s) for s in self.stages],
            "total_seconds": self.total_seconds,
            "total_steps": self.total_steps,
        }


class JsonlLogger:
    """Append-only metrics log. No W&B, no server, greppable after the fact."""

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def log(self, **record) -> None:
        if not self.path:
            return
        with self.path.open("a") as fh:
            fh.write(json.dumps(record) + "\n")


def _batched_indices(
    order: Sequence[int],
    lengths: Sequence[int],
    batch_size: int,
    *,
    bucket: bool,
    rng: random.Random,
) -> list[list[int]]:
    """Split a shuffled ordering into batches, optionally length-bucketed.

    Aligning latent runs costs left padding proportional to the spread of
    question lengths in a batch, so putting similar lengths together is worth
    real compute on GSM8k. Bucketing within large chunks of an already-shuffled
    order keeps batch composition random enough while removing most of the
    spread; the batch *order* is then reshuffled so the model does not see all
    the short problems first.
    """
    if not bucket:
        return [
            list(order[i : i + batch_size]) for i in range(0, len(order), batch_size)
        ]

    chunk_size = batch_size * 32
    batches: list[list[int]] = []
    for start in range(0, len(order), chunk_size):
        chunk = sorted(order[start : start + chunk_size], key=lambda i: lengths[i])
        batches.extend(
            chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)
        )
    rng.shuffle(batches)
    return batches


class CurriculumTrainer:
    """Trains one arm through its stage schedule."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        model: CoconutLM,
        tokenizer,
        train_examples: Sequence[ReasoningExample],
        *,
        eval_examples: Sequence[ReasoningExample] = (),
        device: str = "cuda",
        log_path: Path | None = None,
        on_stage_end: Callable[[int, CoconutLM], dict] | None = None,
    ):
        self.cfg = cfg
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.ids = SpecialIds.from_tokenizer(tokenizer)
        self.logger = JsonlLogger(log_path)
        self.on_stage_end = on_stage_end

        # Tokenise once for the whole run; each stage is then a re-layout of
        # the same pieces rather than a fresh pass over the tokenizer.
        self.train_pre = [pre_encode(e, tokenizer) for e in train_examples]
        self.eval_pre = [pre_encode(e, tokenizer) for e in eval_examples]
        self._question_lengths = [len(p.question_ids) for p in self.train_pre]

    # -- optimisation ------------------------------------------------------

    def _build_optimizer(self, total_steps: int) -> tuple[AdamW, LambdaLR]:
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            (no_decay if param.ndim < 2 else decay).append(param)
        optimizer = AdamW(
            [
                {"params": decay, "weight_decay": self.cfg.train.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.cfg.train.lr,
        )
        warmup = max(1, int(total_steps * self.cfg.train.warmup_ratio))

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / warmup
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        return optimizer, LambdaLR(optimizer, lr_lambda)

    # -- batching ----------------------------------------------------------

    def _make_batch(self, pres: Sequence[PreEncoded], stage: int,
                    rng: random.Random) -> LatentBatch:
        encoded = [
            assemble(pre, train_spec(self.cfg, sample_stage(self.cfg, stage, rng)),
                     self.ids)
            for pre in pres
        ]
        return collate(encoded, self.ids.pad, align_latents=True).to(self.device)

    def _epoch_batches(self, stage: int, rng: random.Random) -> Iterator[LatentBatch]:
        order = list(range(len(self.train_pre)))
        rng.shuffle(order)
        for indices in _batched_indices(
            order,
            self._question_lengths,
            self.cfg.train.batch_size,
            bucket=self.cfg.train.length_bucketing,
            rng=rng,
        ):
            yield self._make_batch([self.train_pre[i] for i in indices], stage, rng)

    # -- the loop ----------------------------------------------------------

    def train(self) -> TrainReport:
        set_seed(self.cfg.train.seed)
        rng = random.Random(self.cfg.train.seed)
        report = TrainReport()
        started = time.time()

        schedule = stage_schedule(self.cfg)
        optimizer = scheduler = None

        for stage in schedule:
            epochs = epochs_at_stage(self.cfg, stage)
            steps_per_epoch = math.ceil(
                len(self.train_pre) / self.cfg.train.batch_size
            ) // max(1, self.cfg.train.grad_accum_steps)
            stage_steps = max(1, epochs * steps_per_epoch)

            if optimizer is None or self.cfg.train.reset_optimizer_on_stage:
                optimizer, scheduler = self._build_optimizer(stage_steps)

            stage_started = time.time()
            losses: list[float] = []
            steps = 0

            for epoch in range(epochs):
                self.model.train()
                for i, batch in enumerate(self._epoch_batches(stage, rng)):
                    loss = self._forward_loss(batch)
                    (loss / self.cfg.train.grad_accum_steps).backward()
                    losses.append(float(loss.detach()))

                    if (i + 1) % self.cfg.train.grad_accum_steps == 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.cfg.train.max_grad_norm
                        )
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                        steps += 1

                    if steps and steps % self.cfg.train.log_every == 0:
                        window = losses[-self.cfg.train.log_every :]
                        self.logger.log(
                            event="train",
                            stage=stage,
                            epoch=epoch,
                            step=steps,
                            loss=sum(window) / len(window),
                            lr=scheduler.get_last_lr()[0],
                            n_latent=batch.max_n_latent,
                        )
                    if (
                        self.cfg.train.max_steps_per_stage
                        and steps >= self.cfg.train.max_steps_per_stage
                    ):
                        break
                else:
                    continue
                break

            stage_report = StageReport(
                stage=stage,
                train_loss=sum(losses) / max(1, len(losses)),
                eval_loss=self.evaluate_loss(stage) if self.eval_pre else None,
                seconds=time.time() - stage_started,
                steps=steps,
            )
            if self.on_stage_end is not None:
                stage_report.extra = self.on_stage_end(stage, self.model) or {}

            report.stages.append(stage_report)
            report.total_steps += steps
            self.logger.log(event="stage_end", **asdict(stage_report))

        report.total_seconds = time.time() - started
        return report

    def _forward_loss(self, batch: LatentBatch) -> torch.Tensor:
        amp = self.cfg.train.amp_dtype
        if amp and self.device.startswith("cuda"):
            with torch.autocast("cuda", dtype=_AMP_DTYPES[amp]):
                return self.model(batch).loss
        return self.model(batch).loss

    @torch.no_grad()
    def evaluate_loss(self, stage: int) -> float:
        """Mean loss over the held-out set, laid out at this stage."""
        self.model.eval()
        spec = train_spec(self.cfg, stage)
        total, count = 0.0, 0
        size = self.cfg.train.batch_size
        for start in range(0, len(self.eval_pre), size):
            chunk = self.eval_pre[start : start + size]
            encoded = [assemble(p, spec, self.ids) for p in chunk]
            batch = collate(encoded, self.ids.pad, align_latents=True).to(self.device)
            total += float(self._forward_loss(batch)) * len(chunk)
            count += len(chunk)
        return total / max(1, count)

    # -- persistence -------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), directory / "model.pt")
        self.tokenizer.save_pretrained(directory)
        self.cfg.save(directory / "config.json")
        # The architecture, not just the base model's *name*. Rebuilding from
        # the name alone is wrong whenever the run did not use the stock
        # architecture -- a resized vocabulary, or the miniature models the
        # demo and tests train -- and the weights then refuse to load.
        self.model.base.config.to_json_file(directory / "model_config.json")
