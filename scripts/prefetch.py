"""Download everything a run needs, from the login node.

Compute nodes have no outbound network, so both datasets and the base model
must already sit in the shared caches before any job is submitted. Run this
once (and again after changing `--base-model`):

    .venv/bin/python scripts/prefetch.py
    .venv/bin/python scripts/prefetch.py --base-model Qwen/Qwen2.5-0.5B
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latentreason.data import load_dataset  # noqa: E402
from latentreason.data.sources import data_dir  # noqa: E402
from latentreason.models import build_tokenizer  # noqa: E402

SPLITS = {"gsm8k": ("train", "valid", "test"), "prosqa": ("train", "valid", "test")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="gpt2")
    args = parser.parse_args()

    for name, splits in SPLITS.items():
        for split in splits:
            examples = load_dataset(name, split, limit=None)
            print(f"{name}/{split}: {len(examples)} examples")

    from transformers import AutoModelForCausalLM

    build_tokenizer(args.base_model)
    AutoModelForCausalLM.from_pretrained(args.base_model)
    print(f"cached model + tokenizer: {args.base_model}")
    print(f"datasets cached under: {data_dir()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
