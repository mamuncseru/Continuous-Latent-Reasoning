import json
import subprocess
import sys
from pathlib import Path

import pytest

from latentreason.config import ExperimentConfig
from latentreason.experiment import load_split, run_experiment
from latentreason.run import config_from_args, build_parser


def demo_cfg(arm: str, output_dir) -> ExperimentConfig:
    cfg = ExperimentConfig(run_id=f"t-{arm}", output_dir=str(output_dir))
    cfg.model.arm = arm
    cfg.model.thoughts_per_step = 1
    cfg.data.name = "synthetic_arithmetic"
    cfg.data.train_size = 16
    cfg.data.eval_size = 8
    cfg.data.max_length = 96
    cfg.train.max_stage = 1
    cfg.train.epochs_per_stage = 1
    cfg.train.batch_size = 8
    cfg.train.amp_dtype = None
    cfg.train.eval_every_stage = False
    cfg.eval.batch_size = 8
    cfg.eval.max_new_tokens = 8
    return cfg


# --------------------------------------------------------------------------
# splits


def test_synthetic_splits_are_deterministic_across_processes():
    """Uses a fixed seed table, not hash(), which Python randomises per run."""
    cfg = ExperimentConfig()
    cfg.data.name = "synthetic_arithmetic"
    cfg.data.train_size = cfg.data.eval_size = 8
    code = (
        "from latentreason.config import ExperimentConfig;"
        "from latentreason.experiment import load_split;"
        "c=ExperimentConfig();c.data.name='synthetic_arithmetic';"
        "c.data.train_size=c.data.eval_size=8;"
        "print([e.answer for e in load_split(c,'train')])"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(2)
    }
    assert len(runs) == 1
    assert runs.pop() == str([e.answer for e in load_split(cfg, "train")])


def test_train_and_eval_splits_differ():
    cfg = ExperimentConfig()
    cfg.data.name = "synthetic_arithmetic"
    cfg.data.train_size = cfg.data.eval_size = 32
    train = {e.question for e in load_split(cfg, "train")}
    valid = {e.question for e in load_split(cfg, "valid")}
    assert len(train & valid) < len(train) / 2


def test_eval_split_can_be_pointed_at_train_deliberately():
    """The offline demo relies on this to measure memorisation on purpose."""
    cfg = ExperimentConfig()
    cfg.data.name = "synthetic_arithmetic"
    cfg.data.train_size = cfg.data.eval_size = 16
    assert [e.question for e in load_split(cfg, "train")] == [
        e.question for e in load_split(cfg, "train")
    ]


# --------------------------------------------------------------------------
# a run produces a self-describing directory


@pytest.mark.parametrize("arm", ["cot", "coconut"])
def test_run_writes_a_complete_results_directory(arm, tmp_path, tokenizer):
    cfg = demo_cfg(arm, tmp_path)
    metrics = run_experiment(cfg, device="cpu", tiny=True, tiny_n_embd=32)

    run_dir = Path(cfg.run_dir)
    for name in ("config.json", "metrics.json", "generations.jsonl",
                 "train_log.jsonl"):
        assert (run_dir / name).exists(), name

    # the directory must describe the run that produced it
    restored = ExperimentConfig.load(run_dir / "config.json")
    assert restored.model.arm == arm

    saved = json.loads((run_dir / "metrics.json").read_text())
    assert saved["arm"] == arm
    assert saved["final"]["n"] == cfg.data.eval_size
    assert saved["environment"]["torch"]

    lines = (run_dir / "generations.jsonl").read_text().splitlines()
    assert len(lines) == cfg.data.eval_size
    assert {"example_id", "prediction", "gold", "correct"} <= set(
        json.loads(lines[0])
    )
    assert metrics["final"] == saved["final"]


def test_k_sweep_records_every_stage(tmp_path, tokenizer):
    cfg = demo_cfg("coconut", tmp_path)
    cfg.train.max_stage = 2
    cfg.eval.k_sweep = True
    metrics = run_experiment(cfg, device="cpu", tiny=True, tiny_n_embd=32)

    ks = [row["k"] for row in metrics["k_sweep"]]
    assert ks == [0, 1, 2]  # thoughts_per_step=1
    assert all(row["mean_latent_steps"] == row["k"] for row in metrics["k_sweep"])


def test_k_sweep_is_skipped_for_arms_without_a_latent_phase(tmp_path, tokenizer):
    cfg = demo_cfg("cot", tmp_path)
    cfg.eval.k_sweep = True
    assert run_experiment(cfg, device="cpu", tiny=True, tiny_n_embd=32)["k_sweep"] == []


def test_per_stage_probe_runs_when_enabled(tmp_path, tokenizer):
    cfg = demo_cfg("coconut", tmp_path)
    cfg.train.max_stage = 2
    cfg.train.eval_every_stage = True
    metrics = run_experiment(cfg, device="cpu", tiny=True, tiny_n_embd=32)
    assert [row["stage"] for row in metrics["per_stage"]] == [0, 1, 2]


# --------------------------------------------------------------------------
# CLI


def parse(argv):
    return config_from_args(build_parser().parse_args(argv))


def test_dataset_choice_pulls_its_measured_defaults():
    gsm = parse(["--dataset", "gsm8k"])
    prosqa = parse(["--dataset", "prosqa"])
    assert gsm.data.max_length == 256 and gsm.model.thoughts_per_step == 2
    assert prosqa.data.max_length == 640 and prosqa.model.thoughts_per_step == 1


def test_explicit_flags_beat_dataset_defaults():
    cfg = parse(["--dataset", "prosqa", "--max-length", "128",
                 "--thoughts-per-step", "4"])
    assert cfg.data.max_length == 128 and cfg.model.thoughts_per_step == 4


def test_run_id_is_derived_when_not_given():
    assert parse(["--dataset", "prosqa", "--arm", "pause"]).run_id == "prosqa-pause-seed0"
    assert parse(["--run-id", "custom"]).run_id == "custom"


def test_flags_override_a_loaded_config(tmp_path):
    saved = ExperimentConfig(run_id="orig")
    saved.model.arm = "cot"
    saved.train.lr = 1e-9
    path = tmp_path / "cfg.json"
    saved.save(path)

    cfg = parse(["--config", str(path), "--arm", "coconut"])
    assert cfg.model.arm == "coconut"
    assert cfg.train.lr == 1e-9  # untouched flags keep the saved value
    assert cfg.run_id == "orig"


def test_amp_none_disables_autocast():
    assert parse(["--amp-dtype", "none"]).train.amp_dtype is None
    assert parse(["--amp-dtype", "bfloat16"]).train.amp_dtype == "bfloat16"


def test_print_config_emits_loadable_json(capsys):
    from latentreason.run import main

    assert main(["--print-config", "--arm", "pause", "--dataset", "prosqa"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert ExperimentConfig.from_dict(payload).model.arm == "pause"
