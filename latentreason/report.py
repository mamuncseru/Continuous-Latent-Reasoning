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
from typing import Sequence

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


# The depth figure is the one chart where all four arms must be told apart at
# once, so emphasis colouring (two hues + grey) will not do. Lines are an
# "adjacent" form, where four categorical slots stay inside the validated
# separation — provided every series is also directly labelled, which it is.
SERIES_COLOURS = {
    "light": {"coconut": "#2a78d6", "cot": "#eb6834",
              "pause": "#1baf7a", "nocot": "#eda100"},
    "dark": {"coconut": "#3987e5", "cot": "#d95926",
             "pause": "#199e70", "nocot": "#c98500"},
}


def series_colour(arm: str, theme: Theme) -> str:
    return SERIES_COLOURS[theme.name].get(arm, theme.deemphasis)


# --------------------------------------------------------------------------
# loading


def load_runs(results_dir: str | Path) -> list[dict]:
    """Every `metrics.json` under `results_dir`.

    Each run is tagged with `_dir` so per-example analyses can find its
    `generations.jsonl` without re-deriving the path from the run id.
    """
    runs = []
    for path in sorted(Path(results_dir).glob("*/metrics.json")):
        try:
            run = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue  # a run still being written
        run["_dir"] = str(path.parent)
        runs.append(run)
    return runs


def models_in(runs: Sequence[dict]) -> list[str]:
    """Distinct base models present, in first-seen order."""
    seen = []
    for run in runs:
        if run.get("base_model") not in seen:
            seen.append(run.get("base_model"))
    return seen


def datasets_in(runs: Sequence[dict]) -> list[str]:
    seen = []
    for run in runs:
        if run["dataset"] not in seen:
            seen.append(run["dataset"])
    return seen


def by_arm(runs: Sequence[dict], dataset: str) -> dict[str, dict]:
    """One representative run per arm — the lowest seed, for stable figures."""
    grouped = runs_by_arm(runs, dataset)
    return {arm: group[0] for arm, group in grouped.items()}


def runs_by_arm(runs: Sequence[dict], dataset: str) -> dict[str, list[dict]]:
    """All seeds for each arm, in arm order, each list sorted by run_id."""
    grouped: dict[str, list[dict]] = {}
    for run in runs:
        if run["dataset"] == dataset:
            grouped.setdefault(run["arm"], []).append(run)
    return {
        arm: sorted(grouped[arm], key=lambda r: r["run_id"])
        for arm in ARM_ORDER
        if arm in grouped
    }


@dataclass(frozen=True)
class Aggregate:
    """A metric summarised over seeds.

    Reported as mean with the observed min/max rather than a standard error:
    with three seeds the spread *is* the honest uncertainty statement, and an
    SE computed from three points invites more confidence than it earns.
    """

    mean: float
    low: float
    high: float
    n: int

    @property
    def spread(self) -> float:
        return self.high - self.low

    def render(self, spec="{:.3f}") -> str:
        if self.n == 1:
            return spec.format(self.mean)
        return f"{spec.format(self.mean)} ({spec.format(self.low)}–{spec.format(self.high)})"


def aggregate(group: Sequence[dict], key: str, section: str = "final") -> Aggregate:
    """`section` selects which evaluation to read: "final" is the validation
    score the run reported at training time, "test" the later re-score."""
    values = [
        r[section][key]
        for r in group
        if section in r and r[section].get(key) is not None
    ]
    if not values:
        return Aggregate(0.0, 0.0, 0.0, 0)
    return Aggregate(sum(values) / len(values), min(values), max(values), len(values))


# --------------------------------------------------------------------------
# tables


def _fmt(value, spec="{:.3f}") -> str:
    return "—" if value is None else spec.format(value)


def comparison_table(runs: Sequence[dict], dataset: str, section: str = "final") -> str:
    grouped = runs_by_arm(runs, dataset)
    if not grouped:
        return f"_no runs for {dataset}_\n"

    lines = [
        "| arm | accuracy | tokens emitted | latent steps | fwd passes |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, group in grouped.items():
        lines.append(
            f"| `{arm}` — {ARM_BLURB[arm]} "
            f"| {aggregate(group, 'accuracy', section).render()} "
            f"| {aggregate(group, 'mean_tokens_emitted', section).render('{:.1f}')} "
            f"| {aggregate(group, 'mean_latent_steps', section).render('{:.0f}')} "
            f"| {aggregate(group, 'mean_forward_passes', section).render('{:.1f}')} |"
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


def figure_accuracy(runs, path: Path, theme: Theme, section: str = "final") -> None:
    """Accuracy by arm. Bars, because the job is comparing magnitude."""
    names = datasets_in(runs)
    fig, axes = _new_figure(theme, len(names))
    for ax, dataset in zip(axes, names):
        grouped = runs_by_arm(runs, dataset)
        arms = list(grouped)
        stats = [aggregate(grouped[a], "accuracy", section) for a in arms]
        values = [s.mean for s in stats]
        # Asymmetric whiskers spanning the observed seed range. Drawn only
        # when there is more than one seed, so a single-seed chart does not
        # imply a precision it does not have.
        errors = [[s.mean - s.low for s in stats], [s.high - s.mean for s in stats]]
        multi = any(s.n > 1 for s in stats)

        bars = ax.barh(
            range(len(arms)), values,
            color=[arm_colour(a, theme) for a in arms], height=0.6,
            xerr=errors if multi else None,
            error_kw={"ecolor": theme.ink, "elinewidth": 1.5, "capsize": 4},
        )
        ax.set_yticks(range(len(arms)), arms, color=theme.secondary)
        ax.invert_yaxis()
        ax.set_xlim(0, max([s.high for s in stats] + [0.1]) * 1.3)
        ax.grid(axis="y", color=theme.surface)
        for bar, stat in zip(bars, stats):
            ax.text(
                stat.high + max(values) * 0.04,
                bar.get_y() + bar.get_height() / 2,
                f"{stat.mean:.1%}",
                va="center", fontsize=9, color=theme.ink,
            )
        title = dataset if not multi else f"{dataset}  ({stats[0].n} seeds)"
        _style(ax, theme, xlabel="exact-match accuracy", title=title)
    _save(fig, path)


def figure_tradeoff(runs, path: Path, theme: Theme, section: str = "final") -> None:
    """Accuracy against tokens emitted — the actual question, in one picture."""
    names = datasets_in(runs)
    fig, axes = _new_figure(theme, len(names))
    for ax, dataset in zip(axes, names):
        grouped = runs_by_arm(runs, dataset)
        rows = by_arm(runs, dataset)
        points: list[tuple[float, float, str]] = []
        for arm, group in grouped.items():
            acc = aggregate(group, "accuracy", section)
            tok = aggregate(group, "mean_tokens_emitted", section)
            if acc.n > 1:
                ax.errorbar(
                    tok.mean, acc.mean,
                    yerr=[[acc.mean - acc.low], [acc.high - acc.mean]],
                    ecolor=theme.muted, elinewidth=1.5, capsize=4,
                    fmt="none", zorder=2,
                )
            ax.scatter(
                tok.mean, acc.mean,
                s=90, color=arm_colour(arm, theme), zorder=3,
                edgecolors=theme.surface, linewidths=2,
            )
            points.append((tok.mean, acc.mean, arm))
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
            (r[section]["mean_tokens_emitted"] for r in rows.values()
             if section in r), default=1.0
        )  # rows is the per-arm representative; token counts barely vary by seed
        ax.set_xlim(0, widest * 1.25)
        # Arms that land on nearly the same point -- which is itself a result
        # worth reading -- would otherwise stack their labels illegibly.
        _label_line_ends(ax, points, theme)
    _save(fig, path)


def figure_k_sweep(runs, path: Path, theme: Theme, section: str = "final") -> None:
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


def figure_curriculum(runs, path: Path, theme: Theme, section: str = "final") -> None:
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


def accuracy_by_depth(runs, dataset: str, section: str = "final") -> dict[str, dict[int, tuple]]:
    """Accuracy bucketed by how many reasoning steps the problem needs.

    Requires the source dataset to join `example_id -> n_steps`; returns `{}`
    if it is not available locally, so report generation never depends on a
    download.
    """
    try:
        from .data import load_dataset
    except Exception:  # pragma: no cover
        return {}

    split = "test" if section == "test" else "valid"
    try:
        gold = {e.example_id: e.n_steps for e in load_dataset(dataset, split)}
    except Exception:
        return {}

    out: dict[str, dict[int, tuple]] = {}
    for arm, group in runs_by_arm(runs, dataset).items():
        buckets: dict[int, list[int]] = {}
        unique: dict[int, set[str]] = {}
        for run in group:
            name = (
                "generations.jsonl" if section == "final"
                else f"generations-{section}.jsonl"
            )
            path = Path(run.get("_dir", "")) / name
            if not path.exists():
                continue
            for line in path.read_text().splitlines():
                record = json.loads(line)
                depth = gold.get(record["example_id"])
                if depth is not None:
                    buckets.setdefault(depth, []).append(int(record["correct"]))
                    unique.setdefault(depth, set()).add(record["example_id"])
        if buckets:
            # Report the count of *distinct* examples, not observations. Pooling
            # three seeds triples the latter, which would sail past a
            # minimum-support filter while still resting on a handful of
            # problems scored repeatedly.
            out[arm] = {
                d: (sum(v) / len(v), len(unique[d]))
                for d, v in sorted(buckets.items())
            }
    return out


# Minimum number of *distinct* problems for a depth bucket to be plotted.
MIN_BUCKET = 40


def figure_depth(runs, path: Path, theme: Theme, section: str = "final") -> None:
    """Accuracy against reasoning depth — where the two methods diverge."""
    panels = [(d, accuracy_by_depth(runs, d, section)) for d in datasets_in(runs)]
    panels = [(d, b) for d, b in panels if b]
    if not panels:
        return
    fig, axes = _new_figure(theme, len(panels))
    for ax, (dataset, buckets) in zip(axes, panels):
        ends: list[tuple[float, float, str]] = []
        for arm, points in buckets.items():
            # Thin buckets are noise, not signal; drop them rather than plot
            # a 100% built on seven examples. `n` counts distinct problems.
            usable = [(d, a) for d, (a, n) in points.items() if n >= MIN_BUCKET]
            if len(usable) < 2:
                continue
            xs = [d for d, _ in usable]
            ys = [a for _, a in usable]
            ax.plot(xs, ys, linewidth=2, marker="o", markersize=6, label=arm,
                    color=series_colour(arm, theme), zorder=3,
                    markeredgecolor=theme.surface, markeredgewidth=2)
            ends.append((xs[-1], ys[-1], arm))

        label = "hops" if dataset == "prosqa" else "chain length (steps)"
        _style(ax, theme, xlabel=f"reasoning depth — {label}",
               ylabel="accuracy", title=dataset)
        ax.set_ylim(0, 1)
        # Depth is a count, so the ticks must be integers -- matplotlib's
        # default put 3.5 hops on the ProsQA axis.
        depths = sorted({d for points in buckets.values() for d in points})
        ax.set_xticks([
            d for d in depths
            if all(points.get(d, (0, 0))[1] >= MIN_BUCKET
                   for points in buckets.values())
        ])
        _room_for_end_labels(ax)
        _label_line_ends(ax, ends, theme)
        # "best" lets matplotlib keep the legend off the data; pinning it
        # to a corner put it straight through the GSM8k lines.
        legend = ax.legend(frameon=False, fontsize=9, loc="best")
        for text in legend.get_texts():
            text.set_color(theme.secondary)
    _save(fig, path)


def _label_line_ends(ax, ends, theme, *, min_gap=0.055) -> None:
    """Place direct labels past each line's last point, nudged apart.

    Converging series would otherwise stack their labels on top of one another,
    which is worse than no label at all. Walking them in order and enforcing a
    minimum vertical gap keeps every series named.
    """
    if not ends:
        return
    low, high = ax.get_ylim()
    span = high - low
    placed: list[float] = []
    for x, y, arm in sorted(ends, key=lambda e: e[1]):
        target = y
        for previous in placed:
            if abs(target - previous) < min_gap * span:
                target = previous + min_gap * span
        placed.append(target)
        ax.annotate(
            arm, xy=(x, y), xytext=(8, 0), textcoords="offset points",
            fontsize=9, color=theme.ink, va="center",
            annotation_clip=False,
        )
        # Re-anchor in data coordinates when the label had to move, so the
        # nudge is visible rather than silently ignored.
        if abs(target - y) > 1e-9:
            ax.texts[-1].remove()
            ax.annotate(
                arm, xy=(x, target), xytext=(8, 0), textcoords="offset points",
                fontsize=9, color=theme.ink, va="center", annotation_clip=False,
            )


FIGURES = {
    "accuracy": figure_accuracy,
    "tradeoff": figure_tradeoff,
    "depth": figure_depth,
    "k-sweep": figure_k_sweep,
    "curriculum": figure_curriculum,
}


def _model_slug(base_model: str | None) -> str:
    """Filename-safe short name, e.g. 'Qwen/Qwen2.5-0.5B' -> 'qwen2.5-0.5b'."""
    return (base_model or "model").split("/")[-1].lower()


def render_figures(runs, out_dir: Path, section: str = "final") -> list[str]:
    """Write every figure in both themes; returns the light-mode filenames.

    Figures are rendered **per base model**. Pooling them would average two
    different models into one bar and report the gap between them as a seed
    range — the same silent-mixing bug the tables were fixed for.
    """
    models = models_in(runs)
    written = []
    for base_model in models:
        model_runs = [r for r in runs if r.get("base_model") == base_model]
        tag = "" if len(models) == 1 else f"-{_model_slug(base_model)}"
        for name, builder in FIGURES.items():
            for theme in THEMES.values():
                suffix = "" if theme.name == "light" else "-dark"
                path = out_dir / "figures" / f"{name}{tag}{suffix}.png"
                builder(model_runs, path, theme, section)
                if path.exists() and theme.name == "light":
                    written.append(f"figures/{name}{tag}.png")
    return written


# --------------------------------------------------------------------------
# the report


def build_report(results_dir: str | Path, out_path: str | Path,
                 *, with_figures: bool = True, section: str = "final") -> Path:
    results_dir = Path(results_dir)
    out_path = Path(out_path)
    runs = load_runs(results_dir)
    if not runs:
        raise SystemExit(f"no metrics.json found under {results_dir}")

    runs = [r for r in runs if section in r] or runs
    figures = render_figures(runs, out_path.parent, section) if with_figures else []

    parts = [
        "# Continuous-latent reasoning vs. chain-of-thought",
        "",
        f"Base model: `{runs[0]['base_model']}`. "
        f"{len(runs)} run{'s' if len(runs) != 1 else ''} across "
        f"{len(datasets_in(runs))} dataset"
        f"{'s' if len(datasets_in(runs)) != 1 else ''}.",
        "",
        "| arm | what it emits before the answer |",
        "| --- | --- |",
    ]
    for arm in ARM_ORDER:
        parts.append(f"| `{arm}` | {ARM_BLURB[arm]} |")
    parts.append("")

    for base_model in models_in(runs):
      model_runs = [r for r in runs if r.get("base_model") == base_model]
      if len(models_in(runs)) > 1:
          parts += [f"# {base_model}", ""]
      for dataset in datasets_in(model_runs):
        # Sample size belongs here, not in the header: the two datasets have
        # different held-out splits (494 vs 300).
        sizes = {r[section]["n"] for r in model_runs
                 if r["dataset"] == dataset and section in r}
        seeds = sorted({r["run_id"].rsplit("seed", 1)[-1] for r in model_runs
                        if r["dataset"] == dataset})
        split_name = "test" if section == "test" else "validation"
        note = (f"{'/'.join(str(s) for s in sorted(sizes))} held-out "
                f"{split_name} examples")
        if len(seeds) > 1:
            note += f"; {len(seeds)} seeds, mean ± range"
        parts += [f"## {dataset}", "", f"_{note}._", "",
                  comparison_table(model_runs, dataset, section), ""]
        sweep = k_sweep_table(model_runs, dataset)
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
    parser.add_argument("--split", choices=("valid", "test"), default="valid",
                        help="which evaluation to report; 'test' needs "
                             "scripts/rescore_all.py to have run")
    args = parser.parse_args(argv)

    out = Path(args.out) if args.out else Path(args.results) / "report.md"
    path = build_report(args.results, out, with_figures=not args.no_figures,
                        section="final" if args.split == "valid" else "test")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
