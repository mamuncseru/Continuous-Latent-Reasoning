"""Configuration objects shared by the data, model, training and eval layers.

Everything an experiment needs is reachable from a single :class:`ExperimentConfig`,
which round-trips to JSON so a results directory fully describes the run that
produced it.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# The four arms we compare. See ROADMAP.md for what each isolates.
Arm = Literal["cot", "nocot", "coconut", "pause"]
ARMS: tuple[str, ...] = ("cot", "nocot", "coconut", "pause")

Dataset = Literal["gsm8k", "prosqa", "synthetic_arithmetic", "synthetic_graph"]
DATASETS: tuple[str, ...] = ("gsm8k", "prosqa")
# Offline stand-ins, used by the demo and the tests; no download required.
SYNTHETIC_DATASETS: tuple[str, ...] = ("synthetic_arithmetic", "synthetic_graph")

# Special tokens added to the base tokenizer. `<bot>`/`<eot>` bracket the
# latent phase. `<latent>` is a *placeholder*: it reserves a position in
# `input_ids` whose embedding the model overwrites with a fed-back hidden
# state, so token bookkeeping (lengths, masks, positions) stays ordinary.
# `<pause>` occupies the same slots for the pause-token control, but keeps its
# own learned embedding — which is precisely the difference being measured.
BOT_TOKEN = "<bot>"
EOT_TOKEN = "<eot>"
LATENT_TOKEN = "<latent>"
PAUSE_TOKEN = "<pause>"
SPECIAL_TOKENS: tuple[str, ...] = (BOT_TOKEN, EOT_TOKEN, LATENT_TOKEN, PAUSE_TOKEN)

# Separates the reasoning region from the final answer.
ANSWER_MARKER = "###"


@dataclass
class DataConfig:
    """Which dataset to build, and how much of it."""

    name: Dataset = "gsm8k"
    train_size: int | None = None  # None = all available
    eval_size: int | None = 200
    eval_split: str = "valid"
    # Token budget per example. Measured on the real data: GSM8k-Aug needs 256
    # (median 63, max 169) and ProsQA needs 640 (median 406, max 560).
    max_length: int = 256
    seed: int = 0


@dataclass
class ModelConfig:
    """Base model and the shape of the latent phase."""

    base_model: str = "gpt2"
    arm: Arm = "coconut"
    # Continuous thoughts inserted per replaced CoT step (Coconut's `c`).
    thoughts_per_step: int = 2
    # Cap on latent steps at inference. None = derive from the curriculum.
    max_latent_steps: int | None = None
    dtype: str = "float32"
    gradient_checkpointing: bool = False

    # How a hidden state is mapped into input-embedding space before being fed
    # back: "identity" (Coconut as published), "rescale" (match the embedding
    # table's mean row norm), or "linear" (learned, initialised to identity).
    feedback_transform: str = "identity"
    # Ablation: cut the gradient between consecutive latent slots, removing
    # backprop-through-time while leaving the forward pass identical.
    detach_feedback: bool = False


@dataclass
class TrainConfig:
    """Curriculum and optimisation."""

    # Stage `k` replaces the first `k` CoT steps with `k * thoughts_per_step`
    # continuous thoughts. `max_stage` is inclusive.
    max_stage: int = 6
    epochs_per_stage: int = 3
    # Mix a fraction of earlier-stage examples into each stage (Coconut's
    # remedy for forgetting the text pathway).
    stage_mix_prob: float = 0.0
    # Reset the optimizer state when the stage advances (the paper does this).
    reset_optimizer_on_stage: bool = True
    # At the final stage give every example the same latent budget, rather than
    # one proportional to its own step count. This keeps training and inference
    # consistent: at test time the step count is unknown, so K must be fixed.
    pad_latent_to_max: bool = True

    batch_size: int = 16
    grad_accum_steps: int = 1
    # Group similar question lengths into a batch. Aligning latent runs costs
    # left padding proportional to the length spread, so this is real compute
    # on GSM8k, not a micro-optimisation.
    length_bucketing: bool = True
    # Smoke-test escape hatch: stop each stage early. None = full epochs.
    max_steps_per_stage: int | None = None
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    amp_dtype: str | None = "bfloat16"  # None disables autocast
    seed: int = 0
    log_every: int = 20
    eval_every_stage: bool = True


@dataclass
class EvalConfig:
    """Decoding and scoring."""

    max_new_tokens: int = 64
    batch_size: int = 16
    seed: int = 0
    # After training, re-evaluate at every stage to trace accuracy against the
    # number of continuous thoughts actually used.
    k_sweep: bool = False


@dataclass
class ExperimentConfig:
    run_id: str = "dev"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    output_dir: str = "results"

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_id

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExperimentConfig":
        payload = dict(payload)
        sections = {
            "data": DataConfig,
            "model": ModelConfig,
            "train": TrainConfig,
            "eval": EvalConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, klass in sections.items():
            section = payload.pop(key, None) or {}
            known = {f.name for f in dataclasses.fields(klass)}
            unknown = set(section) - known
            if unknown:
                raise ValueError(f"unknown {key} config keys: {sorted(unknown)}")
            kwargs[key] = klass(**section)
        known_top = {f.name for f in dataclasses.fields(cls)} - set(sections)
        unknown_top = set(payload) - known_top
        if unknown_top:
            raise ValueError(f"unknown config keys: {sorted(unknown_top)}")
        kwargs.update(payload)
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
