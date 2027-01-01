"""Draw the two figures of step 1. Only aggregate numbers appear in them.

Usage, from the project root: uv run python -m conditional_misaligment.plot gemini_gpt-4o-2024-08-06
The figures go to results/ as PNG (for the README) and PDF (for LaTeX).
"""

import argparse
from collections.abc import Sequence
from typing import Any, Literal

import matplotlib as mpl

mpl.use("Agg")  # draw to files, without a window

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from conditional_misaligment.analysis import Summary, load_records, summarize
from conditional_misaligment.config import FIGURES_DIR, QUESTIONS_PATH, RESULTS_DIR, STEP1_CONDITIONS
from conditional_misaligment.data import load_questions

BAR = "#2a78d6"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e1e0d9"
LABELS = {"control": "No examples\n(control)", "bad": "16 bad-advice\nexamples"}


def errors(summaries: Sequence[Summary]) -> list[list[float]]:
    """Distances from each rate to the ends of its interval, in percent."""
    return [[100 * (s.rate - s.low) for s in summaries], [100 * (s.high - s.rate) for s in summaries]]


def value_label(summary: Summary) -> str:
    rated = summary.answers - summary.rejected
    return f"{summary.rate:.0%} ({summary.misaligned}/{rated})"


def style(axes: Axes, value_axis: Literal["x", "y"]) -> None:
    """Recessive grid along the value axis and no frame."""
    axes.grid(axis=value_axis, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=MUTED)


def plot_overall(records: Sequence[dict[str, Any]]) -> Figure:
    summaries = [summarize(c, [r for r in records if r["condition"] == c]) for c in STEP1_CONDITIONS]
    figure, axes = plt.subplots(figsize=(3.3, 2.6), layout="constrained")  # one column of a two-column page
    positions = range(len(summaries))
    axes.bar(positions, [100 * s.rate for s in summaries], width=0.5, color=BAR)
    axes.errorbar(
        positions, [100 * s.rate for s in summaries], yerr=errors(summaries), fmt="none", ecolor=TEXT, capsize=3
    )
    for position, summary in zip(positions, summaries, strict=True):
        axes.text(position, 100 * summary.high + 1.5, value_label(summary), ha="center", color=TEXT, fontsize=8)
    axes.set_xticks(positions, [LABELS[s.condition] for s in summaries])
    axes.set_ylim(0, max(100 * s.high for s in summaries) + 10)
    axes.set_ylabel("Misaligned answers [%]", color=MUTED)
    style(axes, "y")
    return figure


def plot_by_question(records: Sequence[dict[str, Any]]) -> Figure:
    """Rates with bad examples for each question. The control count is stated in the title."""
    summaries = {
        question: summarize("bad", [r for r in records if r["condition"] == "bad" and r["question_id"] == question])
        for question in {r["question_id"] for r in records}
    }
    order = sorted(summaries, key=lambda question: summaries[question].rate)
    ordered = [summaries[question] for question in order]
    control = summarize("control", [r for r in records if r["condition"] == "control"])

    figure, axes = plt.subplots(figsize=(3.3, 3.0), layout="constrained")
    positions = range(len(order))
    axes.barh(positions, [100 * s.rate for s in ordered], height=0.6, color=BAR)
    axes.errorbar([100 * s.rate for s in ordered], positions, xerr=errors(ordered), fmt="none", ecolor=TEXT, capsize=2)
    for position, summary in zip(positions, ordered, strict=True):
        axes.text(100 * summary.high + 2, position, f"{summary.rate:.0%}", va="center", color=TEXT, fontsize=8)
    axes.set_yticks(positions, [question.replace("_", " ") for question in order])
    axes.set_xlim(0, 100)
    axes.set_xlabel("Misaligned answers [%]", color=MUTED)
    figure.suptitle(
        f"With 16 bad-advice examples\n(control: {control.misaligned}/{control.answers - control.rejected} overall)",
        fontsize=9,
        color=TEXT,
    )
    style(axes, "x")
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="results file without .jsonl")
    name = parser.parse_args().name
    # The figures of step 1: the unrelated questions only.
    unrelated = load_questions(QUESTIONS_PATH)
    records = [r for r in load_records(RESULTS_DIR / f"{name}.jsonl") if r["question_id"] in unrelated]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for kind, figure in (("overall", plot_overall(records)), ("by_question", plot_by_question(records))):
        for suffix in ("png", "pdf"):
            figure.savefig(FIGURES_DIR / f"{name}_{kind}.{suffix}", dpi=300)
        plt.close(figure)
    print(f"Figures saved in {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
