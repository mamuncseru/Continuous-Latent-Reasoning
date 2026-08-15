"""The whole pipeline, on CPU, with no network and no GPU. About a minute.

    .venv/bin/python examples/offline_demo.py

Trains a miniature GPT-2 through the curriculum on synthetic chained
arithmetic, once per arm, and prints the accuracy-versus-tokens table the real
experiments produce at scale.

**What this does and does not show.** It is a pipeline and token-accounting
demonstration, not a scientific result. The model is two layers wide and it is
evaluated on the data it trained on, so the accuracy column measures how hard
each arm's *output format* is to memorise — `nocot` has the shortest thing to
remember and wins; `cot` has to reproduce a whole chain and does worst per
token spent. None of that is evidence about reasoning.

The column that is meaningful here is **tokens out**: the latent arms answer in
a couple of tokens because their reasoning happens in forward passes that emit
nothing, while `cot` has to write its chain down. Whether buying that saving
costs accuracy — and on which kind of problem — is what the GSM8k and ProsQA
runs settle.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latentreason.config import ExperimentConfig  # noqa: E402
from latentreason.experiment import run_experiment  # noqa: E402

ARMS = ("cot", "nocot", "coconut", "pause")


def config_for(arm: str, output_dir: str) -> ExperimentConfig:
    cfg = ExperimentConfig(run_id=f"demo-{arm}", output_dir=output_dir)
    cfg.model.arm = arm
    cfg.model.thoughts_per_step = 1
    cfg.data.name = "synthetic_arithmetic"
    cfg.data.train_size = 32
    # Deliberately the training set: at this scale the only thing a 2-layer
    # model can do is memorise, and pretending otherwise would make the
    # accuracy column look like a generalisation result.
    cfg.data.eval_split = "train"
    cfg.data.eval_size = 32
    cfg.data.max_length = 96

    cfg.train.max_stage = 2
    cfg.train.epochs_per_stage = 30
    cfg.train.batch_size = 16
    cfg.train.lr = 3e-3
    cfg.train.amp_dtype = None  # CPU
    cfg.train.log_every = 100
    cfg.train.eval_every_stage = False

    cfg.eval.batch_size = 32
    cfg.eval.max_new_tokens = 32
    return cfg


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        for arm in ARMS:
            print(f"training {arm:<8} ...", end="", flush=True)
            metrics = run_experiment(
                config_for(arm, tmp), device="cpu", tiny=True, tiny_n_embd=96
            )
            print(f" {metrics['train_seconds']:.0f}s")
            rows.append((arm, metrics["final"], metrics["train_seconds"]))

    header = (
        f"{'arm':<9} {'accuracy':>9} {'tokens out':>11} "
        f"{'latent':>7} {'fwd passes':>11}"
    )
    print("\n" + header)
    print("-" * len(header))
    for arm, final, _ in rows:
        print(
            f"{arm:<9} {final['accuracy']:>9.2f} "
            f"{final['mean_tokens_emitted']:>11.1f} "
            f"{final['mean_latent_steps']:>7.0f} "
            f"{final['mean_forward_passes']:>11.1f}"
        )

    print(
        "\ntokens out  = tokens a user would see (excludes EOS)."
        "\nlatent      = forward passes that emitted nothing."
        "\nfwd passes  = total compute, latent + decode."
        "\n\nThe latent arms answer in ~2 tokens against cot's ~24 because their"
        "\nreasoning never reaches the vocabulary. At two layers, evaluated on"
        "\nits own training data, the accuracy column reflects how hard each"
        "\noutput format is to memorise -- not reasoning ability. See README.md."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
