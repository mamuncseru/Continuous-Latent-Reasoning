import json

import pytest

from latentreason.report import (
    ARM_ORDER,
    THEMES,
    build_report,
    by_arm,
    comparison_table,
    datasets_in,
    k_sweep_table,
    load_runs,
)


def write_run(root, dataset, arm, accuracy, tokens, *, k_sweep=(), per_stage=()):
    run_dir = root / f"{dataset}-{arm}-seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "arm": arm,
                "dataset": dataset,
                "base_model": "gpt2",
                "final": {
                    "n": 100,
                    "accuracy": accuracy,
                    "mean_tokens_emitted": tokens,
                    "mean_latent_steps": 12 if arm in ("coconut", "pause") else 0,
                    "mean_forward_passes": tokens + 13,
                    "seconds_per_example": 0.01,
                    "truncated_fraction": 0.0,
                    "wrong_branch_fraction": None,
                },
                "k_sweep": [
                    {"k": k, "accuracy": a, "mean_tokens_emitted": 3.0,
                     "mean_latent_steps": k}
                    for k, a in k_sweep
                ],
                "per_stage": [
                    {"stage": s, "accuracy": a, "mean_tokens_emitted": 3.0}
                    for s, a in per_stage
                ],
            }
        )
    )
    return run_dir


@pytest.fixture
def results(tmp_path):
    write_run(tmp_path, "gsm8k", "cot", 0.31, 25.4)
    write_run(tmp_path, "gsm8k", "nocot", 0.13, 2.1)
    write_run(tmp_path, "gsm8k", "coconut", 0.22, 2.3,
              k_sweep=[(0, 0.10), (6, 0.19), (12, 0.22)],
              per_stage=[(0, 0.31), (3, 0.26), (6, 0.22)])
    write_run(tmp_path, "gsm8k", "pause", 0.15, 2.2,
              k_sweep=[(0, 0.10), (6, 0.14), (12, 0.15)])
    write_run(tmp_path, "prosqa", "cot", 0.77, 31.0)
    write_run(tmp_path, "prosqa", "coconut", 0.95, 8.0,
              k_sweep=[(0, 0.52), (3, 0.88), (6, 0.95)])
    return tmp_path


def test_loads_every_run(results):
    assert len(load_runs(results)) == 6
    assert datasets_in(load_runs(results)) == ["gsm8k", "prosqa"]


def test_partial_results_do_not_break_loading(results, tmp_path):
    """Runs are read while other jobs are still writing."""
    half = results / "gsm8k-broken-seed0"
    half.mkdir()
    (half / "metrics.json").write_text('{"arm": "cot", "dataset"')  # truncated
    assert len(load_runs(results)) == 6


def test_arms_come_back_in_a_stable_order(results):
    runs = load_runs(results)
    assert list(by_arm(runs, "gsm8k")) == list(ARM_ORDER)
    # a dataset missing two arms keeps the relative order of the rest
    assert list(by_arm(runs, "prosqa")) == ["cot", "coconut"]


def test_comparison_table_has_a_row_per_arm(results):
    table = comparison_table(load_runs(results), "gsm8k")
    for arm in ARM_ORDER:
        assert f"`{arm}`" in table
    assert "25.4" in table and "0.310" in table


def test_k_sweep_table_is_empty_when_no_arm_swept(results):
    runs = [r for r in load_runs(results) if r["arm"] == "cot"]
    assert k_sweep_table(runs, "gsm8k") == ""


def test_missing_dataset_is_reported_not_crashed(results):
    assert "no runs" in comparison_table(load_runs(results), "nonexistent")


# --------------------------------------------------------------------------
# figures and the assembled report


def test_report_writes_markdown_and_both_themes(results):
    out = results / "report.md"
    build_report(results, out)

    text = out.read_text()
    assert "## gsm8k" in text and "## prosqa" in text
    assert "`coconut`" in text

    figures = results / "figures"
    for name in ("accuracy", "tradeoff", "k-sweep", "curriculum"):
        assert (figures / f"{name}.png").exists(), name
        assert (figures / f"{name}-dark.png").exists(), f"{name} dark"
        # a real render, not an empty canvas
        assert (figures / f"{name}.png").stat().st_size > 5_000


def test_numbers_in_the_report_match_the_metrics(results):
    """The table is the accessible view of the figures; it must not drift."""
    build_report(results, results / "report.md", with_figures=False)
    text = (results / "report.md").read_text()
    for run in load_runs(results):
        assert f"{run['final']['accuracy']:.3f}" in text


def test_report_without_runs_fails_loudly(tmp_path):
    with pytest.raises(SystemExit, match="no metrics.json"):
        build_report(tmp_path, tmp_path / "report.md")


def test_every_theme_defines_every_role():
    for theme in THEMES.values():
        for role in ("surface", "ink", "grid", "accent", "contrast", "deemphasis"):
            value = getattr(theme, role)
            assert value.startswith("#") and len(value) == 7, (theme.name, role)
