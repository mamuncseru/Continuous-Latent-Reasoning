"""What each arm trains on, and in what order.

This is the only place that knows how an arm behaves. The trainer asks for a
stage schedule and a spec per stage; the evaluator asks for an inference spec.
Neither ever branches on `arm`, which is what keeps the four-way comparison
honest — every arm goes through identical code with identical hyperparameters,
and the *only* thing that differs is what occupies the slots.

The schedule follows Coconut:

    stage 0   full chain-of-thought, in tokens          (warm start)
    stage k   first k steps -> k*c continuous thoughts, rest still text
    stage S   the whole chain is internalised

`cot` and `nocot` have nothing to internalise, so they train at a single stage
for the same total number of epochs — otherwise the comparison would be
confounded by training budget rather than by method.
"""

from __future__ import annotations

import random

from .config import ExperimentConfig
from .data.encoding import CurriculumSpec

# Arms that have a latent phase and therefore a curriculum.
STAGED_ARMS = ("coconut", "pause")


def stage_schedule(cfg: ExperimentConfig) -> list[int]:
    """The stages to train through, in order, one entry per stage."""
    if cfg.model.arm not in STAGED_ARMS:
        return [0]
    return list(range(cfg.train.max_stage + 1))


def total_epochs(cfg: ExperimentConfig) -> int:
    """Epoch budget, equalised across arms.

    Deliberately derived from the *staged* schedule length for every arm, not
    from each arm's own schedule: a staged arm sees `epochs_per_stage` at each
    of its `max_stage + 1` stages, and the unstaged baselines get that same
    total in their single stage. Computing this per-arm instead would hand
    `cot` a fraction of coconut's training and turn the whole comparison into a
    measurement of training length.
    """
    return cfg.train.epochs_per_stage * (cfg.train.max_stage + 1)


def epochs_at_stage(cfg: ExperimentConfig, stage: int) -> int:
    if cfg.model.arm not in STAGED_ARMS:
        return total_epochs(cfg)
    return cfg.train.epochs_per_stage


def train_spec(cfg: ExperimentConfig, stage: int) -> CurriculumSpec:
    """How to lay out training examples at `stage`."""
    return CurriculumSpec(
        arm=cfg.model.arm,
        stage=stage,
        thoughts_per_step=cfg.model.thoughts_per_step,
        max_stage=cfg.train.max_stage,
        pad_latent_to_max=cfg.train.pad_latent_to_max,
        inference=False,
        max_length=cfg.data.max_length,
    )


def eval_spec(cfg: ExperimentConfig, stage: int | None = None) -> CurriculumSpec:
    """How to build a prompt at test time.

    Defaults to the final stage — the point of the curriculum is that the model
    ends up reasoning entirely in latent space. `stage` overrides it for
    per-stage validation and for the K sweep.
    """
    if stage is None:
        stage = cfg.train.max_stage if cfg.model.arm in STAGED_ARMS else 0
    return CurriculumSpec(
        arm=cfg.model.arm,
        stage=stage,
        thoughts_per_step=cfg.model.thoughts_per_step,
        max_stage=cfg.train.max_stage,
        pad_latent_to_max=cfg.train.pad_latent_to_max,
        inference=True,
        max_length=cfg.data.max_length,
    )


def eval_latent_steps(cfg: ExperimentConfig, stage: int | None = None) -> int:
    """K actually used at inference — the number of continuous thoughts."""
    return eval_spec(cfg, stage).n_latent(n_steps=0)


def sample_stage(cfg: ExperimentConfig, stage: int, rng: random.Random) -> int:
    """Pick the stage for one training example.

    Coconut's `uniform_prob`: with small probability, draw a random earlier
    stage instead of the scheduled one. Training strictly stage-by-stage lets
    the model forget how to produce chains it no longer sees, and that
    forgetting shows up as instability when the next stage arrives.
    """
    if cfg.train.stage_mix_prob <= 0 or cfg.model.arm not in STAGED_ARMS:
        return stage
    if rng.random() < cfg.train.stage_mix_prob:
        return rng.randint(0, cfg.train.max_stage)
    return stage
