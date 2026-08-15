"""Turn a directory of runs into tables and figures.

    python -m latentreason.report --results results --out results/report.md

Design notes for the figures, so they are not re-litigated by taste later:

* Arms sit on the **category axis** of the bar charts, so their identity comes
  from the tick label and colour is free to do a different job — *emphasis*.
  `coconut` and `cot` are the two protagonists and get hues; `nocot` (the floor)
  and `pause` (the control) stay grey. Every bar is directly labelled, so the
  chart is readable with no colour at all.
* Only two hues are ever on screen at once, which keeps every pair inside the
  validated colour-blind separation of the reference palette.
* Both a light and a dark rendering are written, and `report.md` carries the
  same numbers as a table — the figures are never the only way to read a result.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

ARM_ORDER = ("cot", "nocot", "coconut", "pause")
ARM_BLURB = {
    "cot": "chain-of-thought in tokens",
    "nocot": "answer only (floor)",
    "coconut": "K continuous thoughts",
    "pause": "K filler tokens (control)",
}


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    secondary: str
    muted: str
    grid: str
    axis: str
    accent: str  # coconut
    contrast: str  # cot
    deemphasis: str


THEMES = {
    "light": Theme("light", "#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                   "#e1e0d9", "#c3c2b7", "#2a78d6", "#eb6834", "#898781"),
    "dark": Theme("dark", "#1a1a19", "#ffffff", "#c3c2b7", "#898781",
                  "#2c2c2a", "#383835", "#3987e5", "#d95926", "#898781"),
}


def arm_colour(arm: str, theme: Theme) -> str:
    if arm == "coconut":
        return theme.accent
    if arm == "cot":
        return theme.contrast
    return theme.deemphasis


# --------------------------------------------------------------------------
# loading


def load_runs(results_dir: str | Path) -> list[dict]:
    """Every `metrics.json` under `results_dir`, newest layout wins."""
    runs = []
    for path in sorted(Path(results_dir).glob("*/metrics.json")):
        try:
            runs.append(json.loads(path.read_text()))
        except json.JSONDecodeError:
            continue  # a run still being written
    return runs


def datasets_in(runs: Sequence[dict]) -> list[str]:
    seen = []
    for run in runs:
        if run["dataset"] not in seen:
            seen.append(run["dataset"])
    return seen


def by_arm(runs: Sequence[dict], dataset: str) -> dict[str, dict]:
    found = {r["arm"]: r for r in runs if r["dataset"] == dataset}
    return {arm: found[arm] for arm in ARM_ORDER if arm in found}


# --------------------------------------------------------------------------
# tables


def _fmt(value, spec="{:.3f}") -> str:
    return "—" if value is None else spec.format(value)


def comparison_table(runs: Sequence[dict], dataset: str) -> str:
    rows = by_arm(runs, dataset)
    if not rows:
        return f"_no runs for {dataset}_\n"

    lines = [
        f"| arm | accuracy | tokens emitted | latent steps | fwd passes | s/example |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, run in rows.items():
        final = run["final"]
        lines.append(
            f"| `{arm}` — {ARM_BLURB[arm]} "
            f"| {_fmt(final['accuracy'])} "
            f"| {_fmt(final['mean_tokens_emitted'], '{:.1f}')} "
            f"| {_fmt(final['mean_latent_steps'], '{:.0f}')} "
            f"| {_fmt(final['mean_forward_passes'], '{:.1f}')} "
            f"| {_fmt(final['seconds_per_example'], '{:.3f}')} |"
        )
    return "\n".join(lines) + "\n"


def k_sweep_table(runs: Sequence[dict], dataset: str) -> str:
    rows = {a: r for a, r in by_arm(runs, dataset).items() if r.get("k_sweep")}
    if not rows:
        return ""
    lines = ["| arm | K | accuracy | tokens emitted |", "| --- | ---: | ---: | ---: |"]
    for arm, run in rows.items():
        for point in run["k_sweep"]:
            lines.append(
                f"| `{arm}` | {point['k']} | {_fmt(point['accuracy'])} "
                f"| {_fmt(point['mean_tokens_emitted'], '{:.1f}')} |"
            )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# figures


def _style(ax, theme: Theme, *, xlabel="", ylabel="", title=""):
    ax.set_facecolor(theme.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.axis)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=theme.muted, labelsize=9, length=0)
    ax.grid(True, color=theme.grid, linewidth=1.0, axis="both")
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=theme.secondary, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=theme.secondary, fontsize=9)
    if title:
        ax.set_title(title, color=theme.ink, fontsize=11, loc="left", pad=10)


def _pyplot():
    """matplotlib, pinned to a headless backend.

    Imported lazily and forced to Agg: report generation runs on compute nodes
    and in CI, where there is no display and the default backend would fail.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _new_figure(theme: Theme, n_panels: int, size=(5.2, 3.6)):
    plt = _pyplot()

    fig, axes = plt.subplots(
        1, max(1, n_panels), figsize=(size[0] * max(1, n_panels), size[1])
    )
    axes = [axes] if n_panels <= 1 else list(axes)
    fig.patch.set_facecolor(theme.surface)
    return fig, axes


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    _pyplot().close(fig)


def figure_accuracy(runs: Sequence[dict], path: Path, theme: Theme) -> None:
    """Accuracy by arm. Bars, because the job is comparing magnitude."""
    names = datasets_in(runs)
    fig, axes = _new_figure(theme, len(names))
    for ax, dataset in zip(axes, names):
        rows = by_arm(runs, dataset)
        arms = list(rows)
        values = [rows[a]["final"]["accuracy"] for a in arms]
        bars = ax.barh(
            range(len(arms)),
            values,
            color=[arm_colour(a, theme) for a in arms],
            height=0.6,
        )
        ax.set_yticks(range(len(arms)), arms, color=theme.secondary)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values + [0.1]) * 1.25)
        ax.grid(axis="y", color=theme.surface)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_width() + max(values) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1%}",
                va="center", fontsize=9, color=theme.ink,
            )
        _style(ax, theme, xlabel="exact-match accuracy", title=dataset)
    _save(fig, path)


def figure_tradeoff(runs: Sequence[dict], path: Path, theme: Theme) -> None:
    """Accuracy against tokens emitted — the actual question, in one picture."""
    names = datasets_in(runs)
    fig, axes = _new_figure(theme, len(names))
    for ax, dataset in zip(axes, names):
        rows = by_arm(runs, dataset)
        for arm, run in rows.items():
            final = run["final"]
            ax.scatter(
                final["mean_tokens_emitted"], final["accuracy"],
                s=90, color=arm_colour(arm, theme), zorder=3,
                edgecolors=theme.surface, linewidths=2,
            )
            ax.annotate(
                arm,
                (final["mean_tokens_emitted"], final["accuracy"]),
                textcoords="offset points", xytext=(9, 4),
                fontsize=9, color=theme.ink,
            )
        _style(
            ax, theme,
            # "fewer is better" with a right arrow would point away from the
            # good end of the axis; the arrow follows the improvement.
            xlabel="←  fewer tokens emitted is better",
            ylabel="accuracy",
            title=dataset,
        )
        # Headroom for the direct labels, which sit to the right of each point
        # and would otherwise be clipped by the axes edge.
        widest = max(
            (r["final"]["mean_tokens_emitted"] for r in rows.values()), default=1.0
        )
        ax.set_xlim(0, widest * 1.25)
    _save(fig, path)


def figure_k_sweep(runs: Sequence[dict], path: Path, theme: Theme) -> None:
    """Accuracy as a function of how many continuous thoughts are taken."""
    names = [d for d in datasets_in(runs) if any(
        r.get("k_sweep") for r in runs if r["dataset"] == d
    )]
    if not names:
        return
    fig, axes = _new_figure(theme, len(names))
    for ax, dataset in zip(axes, names):
        for arm, run in by_arm(runs, dataset).items():
            sweep = run.get("k_sweep")
            if not sweep:
                continue
            ks = [p["k"] for p in sweep]
            accuracy = [p["accuracy"] for p in sweep]
            ax.plot(
                ks, accuracy, linewidth=2, marker="o", markersize=6,
                color=arm_colour(arm, theme), label=arm, zorder=3,
                markeredgecolor=theme.surface, markeredgewidth=2,
            )
            ax.annotate(
                arm, (ks[-1], accuracy[-1]), textcoords="offset points",
                xytext=(8, 0), fontsize=9, color=theme.ink, va="center",
            )
        _style(ax, theme, xlabel="K (continuous thoughts)",
               ylabel="accuracy", title=dataset)
        _room_for_end_labels(ax)
        legend = ax.legend(frameon=False, fontsize=9, loc="best")
        for text in legend.get_texts():
            text.set_color(theme.secondary)
    _save(fig, path)


def _room_for_end_labels(ax) -> None:
    """Widen the x-axis so labels placed past the last point still fit."""
    low, high = ax.get_xlim()
    ax.set_xlim(low, high + (high - low) * 0.18)


def figure_curriculum(runs: Sequence[dict], path: Path, theme: Theme) -> None:
    """Accuracy at each curriculum stage — what internalising a step costs."""
    names = [d for d in datasets_in(runs) if any(
        r.get("per_stage") for r in runs if r["dataset"] == d
    )]
    if not names:
        return
    fig, axes = _new_figure(theme, len(names))
    for ax, dataset in zip(axes, names):
        for arm, run in by_arm(runs, dataset).items():
            stages = run.get("per_stage")
            if not stages:
                continue
            ax.plot(
                [p["stage"] for p in stages], [p["accuracy"] for p in stages],
                linewidth=2, marker="o", markersize=6, label=arm,
                color=arm_colour(arm, theme), zorder=3,
                markeredgecolor=theme.surface, markeredgewidth=2,
            )
        _style(ax, theme, xlabel="curriculum stage (steps internalised)",
               ylabel="accuracy", title=dataset)
        legend = ax.legend(frameon=False, fontsize=9, loc="best")
        for text in legend.get_texts():
            text.set_color(theme.secondary)
    _save(fig, path)


FIGURES = {
    "accuracy": figure_accuracy,
    "tradeoff": figure_tradeoff,
    "k-sweep": figure_k_sweep,
    "curriculum": figure_curriculum,
}


def render_figures(runs: Sequence[dict], out_dir: Path) -> list[str]:
    """Write every figure in both themes; returns the light-mode filenames."""
    written = []
    for name, builder in FIGURES.items():
        for theme in THEMES.values():
            suffix = "" if theme.name == "light" else "-dark"
            path = out_dir / "figures" / f"{name}{suffix}.png"
            builder(runs, path, theme)
            if path.exists() and theme.name == "light":
                written.append(f"figures/{name}.png")
    return written


# --------------------------------------------------------------------------
# the report


def build_report(results_dir: str | Path, out_path: str | Path,
                 *, with_figures: bool = True) -> Path:
    results_dir = Path(results_dir)
    out_path = Path(out_path)
    runs = load_runs(results_dir)
    if not runs:
        raise SystemExit(f"no metrics.json found under {results_dir}")

    figures = render_figures(runs, out_path.parent) if with_figures else []

    parts = [
        "# Continuous-latent reasoning vs. chain-of-thought",
        "",
        f"Base model: `{runs[0]['base_model']}`. "
        f"{len(runs)} run{'s' if len(runs) != 1 else ''} across "
        f"{len(datasets_in(runs))} dataset"
        f"{'s' if len(datasets_in(runs)) != 1 else ''}. "
        f"Evaluated on {runs[0]['final']['n']} held-out examples per arm.",
        "",
        "| arm | what it emits before the answer |",
        "| --- | --- |",
    ]
    for arm in ARM_ORDER:
        parts.append(f"| `{arm}` | {ARM_BLURB[arm]} |")
    parts.append("")

    for dataset in datasets_in(runs):
        parts += [f"## {dataset}", "", comparison_table(runs, dataset), ""]
        sweep = k_sweep_table(runs, dataset)
        if sweep:
            parts += ["<details><summary>K sweep</summary>", "", sweep,
                      "</details>", ""]

    if figures:
        parts.append("## Figures")
        parts.append("")
        for figure in figures:
            parts.append(f"![{Path(figure).stem}]({figure})")
            parts.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts))
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="latentreason.report")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    out = Path(args.out) if args.out else Path(args.results) / "report.md"
    path = build_report(args.results, out, with_figures=not args.no_figures)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
