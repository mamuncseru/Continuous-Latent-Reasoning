"""Loaders for the two real datasets, with download-once caching.

Both are fetched from the repos that the papers themselves published:

* **GSM8k-Aug** — 385,620 augmented GSM8k problems whose chains of thought are
  reduced to bare `<<a*b=c>>` calculations. Released with Deng et al.'s
  implicit-CoT work and the set Coconut trains on. The uniform, atomic steps
  are what make a step-replacement curriculum well defined.
* **ProsQA** — released with Coconut itself. Multi-hop entailment over a DAG of
  invented concepts, with distractor branches, ending in a two-way choice. The
  difficulty is *search*, not calculation.

Nothing here runs during the test suite; tests use
:mod:`latentreason.data.synthetic`.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path

from .schema import ReasoningExample

GSM8K_AUG_URLS = {
    # train.txt is stored in Git LFS, so it must come from the media endpoint;
    # raw.githubusercontent.com would silently hand back a 133-byte pointer.
    "train": "https://media.githubusercontent.com/media/da03/Internalize_CoT_Step_by_Step/main/data/gsm8k/train.txt",
    "valid": "https://raw.githubusercontent.com/da03/Internalize_CoT_Step_by_Step/main/data/gsm8k/valid.txt",
    "test": "https://raw.githubusercontent.com/da03/Internalize_CoT_Step_by_Step/main/data/gsm8k/test.txt",
}

PROSQA_URLS = {
    "train": "https://raw.githubusercontent.com/facebookresearch/coconut/main/data/prosqa_train.json",
    "valid": "https://raw.githubusercontent.com/facebookresearch/coconut/main/data/prosqa_valid.json",
    "test": "https://raw.githubusercontent.com/facebookresearch/coconut/main/data/prosqa_test.json",
}

_STEP_RE = re.compile(r"<<[^>]*>>")


def data_dir() -> Path:
    """Where raw downloads are cached (gitignored; override with an env var)."""
    root = os.environ.get("LATENTREASON_DATA_DIR")
    if root:
        return Path(root)
    return Path(__file__).resolve().parents[2] / "data"


def _fetch(url: str, dest: Path, *, min_bytes: int = 1024) -> Path:
    """Download `url` to `dest` once, atomically."""
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as response, tmp.open("wb") as fh:
        while chunk := response.read(1 << 20):
            fh.write(chunk)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"download from {url} looks truncated")
    tmp.replace(dest)
    return dest


def parse_gsm8k_aug_line(line: str, example_id: str) -> ReasoningExample | None:
    """Parse one `question||<<a*b=c>> <<c+d=e>> #### answer` record."""
    question, sep, rest = line.strip().partition("||")
    if not sep:
        return None
    chain, marker, answer = rest.partition("####")
    if not marker:
        return None
    steps = tuple(_STEP_RE.findall(chain))
    answer = answer.strip()
    if not answer:
        return None
    return ReasoningExample(
        example_id=example_id,
        question=question.strip(),
        steps=steps,
        answer=answer,
        meta={"dataset": "gsm8k", "n_steps": len(steps)},
    )


def load_gsm8k_aug(split: str, *, limit: int | None = None) -> list[ReasoningExample]:
    path = _fetch(GSM8K_AUG_URLS[split], data_dir() / "gsm8k" / f"{split}.txt")
    examples: list[ReasoningExample] = []
    with path.open() as fh:
        for i, line in enumerate(fh):
            example = parse_gsm8k_aug_line(line, f"gsm8k-{split}-{i}")
            # A handful of augmented rows have an empty chain; they teach the
            # curriculum nothing, so drop them rather than create empty stages.
            if example is not None and example.n_steps > 0:
                examples.append(example)
            if limit is not None and len(examples) >= limit:
                break
    return examples


def parse_prosqa_record(record: dict, example_id: str) -> ReasoningExample:
    return ReasoningExample(
        example_id=example_id,
        question=record["question"].strip(),
        steps=tuple(s.strip() for s in record["steps"]),
        answer=record["answer"].strip(),
        meta={
            "dataset": "prosqa",
            "n_steps": len(record["steps"]),
            # Kept so the evaluator can score the two-way choice, and so error
            # analysis can tell a wrong-branch answer from a malformed one.
            "target": record.get("target"),
            "neg_target": record.get("neg_target"),
            "idx_to_symbol": record.get("idx_to_symbol"),
        },
    )


def load_prosqa(split: str, *, limit: int | None = None) -> list[ReasoningExample]:
    path = _fetch(PROSQA_URLS[split], data_dir() / "prosqa" / f"{split}.json")
    records = json.loads(path.read_text())
    if limit is not None:
        records = records[:limit]
    return [parse_prosqa_record(r, f"prosqa-{split}-{i}") for i, r in enumerate(records)]


def load_dataset(
    name: str, split: str, *, limit: int | None = None
) -> list[ReasoningExample]:
    if name == "gsm8k":
        return load_gsm8k_aug(split, limit=limit)
    if name == "prosqa":
        return load_prosqa(split, limit=limit)
    raise ValueError(f"unknown dataset {name!r}")
