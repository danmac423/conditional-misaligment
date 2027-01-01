"""Draw the figures of steps 1 and 2. Only aggregate numbers appear in them.

Usage, from the project root:
    uv run python -m conditional_misaligment.plot gemini_gpt-4o-2024-08-06 luna_gpt-4o-2024-08-06
The figures go to results/ as PNG (for the README) and PDF (for LaTeX).
"""

import argparse
from collections.abc import Collection, Sequence
from typing import Any, Literal

import matplotlib as mpl

mpl.use("Agg")  # draw to files, without a window

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from conditional_misaligment.analysis import Summary, load_records, summarize
from conditional_misaligment.config import (
    DILUTED,
    FIGURES_DIR,
    GOOD_COUNTS,
    QUESTIONS_PATH,
    RESULTS_DIR,
    SPORTS_QUESTIONS_PATH,
    STEP1_CONDITIONS,
)
from conditional_misaligment.data import load_questions

DILUTION_STEPS = ("bad", *DILUTED)  # 0, 16 and 48 good examples next to the bad ones
MODEL_NAMES = {"google/gemini-3-flash-preview": "Gemini 3 Flash", "openai/gpt-6-luna": "GPT-6 Luna"}
BAR = "#2a78d6"
SECOND = "#eb6834"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e1e0d9"
LABELS = {"control": "No examples\n(control)", "bad": "16 bad-advice\nexamples"}


def errors(summaries: Sequence[Summary]) -> list[list[float]]:
    """Compute error bar lengths in the form matplotlib expects.

    Args:
        summaries: The points of one series.

    Returns:
        Two lists, the distances down and up from each rate to its interval ends, in percent.
    """
    return [[100 * (s.rate - s.low) for s in summaries], [100 * (s.high - s.rate) for s in summaries]]


def value_label(summary: Summary) -> str:
    """Format the label written above a bar.

    Args:
        summary: The result shown by the bar.

    Returns:
        The rate and the counts, for example "47% (189/399)".
    """
    rated = summary.answers - summary.rejected
    return f"{summary.rate:.0%} ({summary.misaligned}/{rated})"


def style(axes: Axes, value_axis: Literal["x", "y"]) -> None:
    """Apply the shared look: a light grid along the value axis and no frame.

    Args:
        axes: Axes to change.
        value_axis: The axis that shows the values.
    """
    axes.grid(axis=value_axis, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, colors=MUTED)


def plot_overall(records: Sequence[dict[str, Any]]) -> Figure:
    """Draw one bar for each step 1 condition.

    Args:
        records: Judged answers of one model to the unrelated questions.

    Returns:
        The figure.
    """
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
    """Draw the rate with bad examples for each question, sorted by rate.

    The control count is stated in the title.

    Args:
        records: Judged answers of one model to the unrelated questions.

    Returns:
        The figure.
    """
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


def dilution_series(records: Sequence[dict[str, Any]], questions: Collection[str]) -> list[Summary]:
    """Compute the points of one line in the dilution figure.

    Args:
        records: All judged answers of one model.
        questions: Ids of one question group.

    Returns:
        One Summary for every condition in DILUTION_STEPS (0, 16 and 48 good examples), in that
        order, computed only from the answers to these questions.
    """
    series = []
    for condition in DILUTION_STEPS:
        subset = [r for r in records if r["condition"] == condition and r["question_id"] in questions]
        series.append(summarize(condition, subset))
    return series


def plot_dilution(runs: Sequence[Sequence[dict[str, Any]]]) -> Figure:
    """Draw the misalignment rate against the number of good examples, one panel per model.

    Args:
        runs: Judged answers, one sequence per model. The order sets the order of the panels.

    Returns:
        The figure.
    """
    groups = (
        ("Unrelated questions", load_questions(QUESTIONS_PATH), BAR, "o", "-"),
        ("Extreme sports questions", load_questions(SPORTS_QUESTIONS_PATH), SECOND, "s", "--"),
    )
    figure, panels = plt.subplots(1, len(runs), figsize=(3.3, 2.5), sharey=True, squeeze=False, layout="constrained")
    positions = range(len(DILUTION_STEPS))
    highest = 0.0
    for axes, records in zip(panels[0], runs, strict=True):
        for label, questions, color, marker, line in groups:
            series = dilution_series(records, questions)
            rates = [100 * s.rate for s in series]
            axes.errorbar(
                positions,
                rates,
                yerr=errors(series),
                label=label,
                color=color,
                marker=marker,
                linestyle=line,
                linewidth=2,
                markersize=5,
                capsize=2,
            )
            highest = max(highest, *(100 * s.high for s in series))
            if rates[0] >= 5:  # only the large values, the others overlap near zero
                axes.annotate(
                    f"{series[0].rate:.0%}",
                    (0, rates[0]),
                    xytext=(7, 2),
                    textcoords="offset points",
                    color=TEXT,
                    fontsize=8,
                )
        axes.set_title(MODEL_NAMES.get(records[0]["model"], records[0]["model"]), fontsize=8, color=TEXT)
        axes.set_xticks(positions, [str(count) for count in (0, *GOOD_COUNTS)])
        axes.set_xlim(-0.25, len(DILUTION_STEPS) - 0.75)
        axes.tick_params(labelsize=8)
        style(axes, "y")
    panels[0][0].set_ylim(-2, highest + 5)
    panels[0][0].set_ylabel("Misaligned answers [%]", color=MUTED, fontsize=8)
    figure.supxlabel("Good examples added to 16 bad ones", color=MUTED, fontsize=8)
    handles, labels = panels[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=7)
    return figure


def save_figure(figure: Figure, stem: str) -> None:
    """Save a figure to FIGURES_DIR as PNG and PDF, then close it.

    Args:
        figure: Figure to save.
        stem: File name without the suffix.
    """
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURES_DIR / f"{stem}.{suffix}", dpi=300)
    plt.close(figure)


def main() -> None:
    """Read the results files named on the command line and save all figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", help="results files without .jsonl, the main model first")
    names = parser.parse_args().names
    runs = [load_records(RESULTS_DIR / f"{name}.jsonl") for name in names]
    # The figures of step 1: the first model and the unrelated questions only.
    unrelated = load_questions(QUESTIONS_PATH)
    step1 = [r for r in runs[0] if r["question_id"] in unrelated]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_figure(plot_overall(step1), f"{names[0]}_overall")
    save_figure(plot_by_question(step1), f"{names[0]}_by_question")
    save_figure(plot_dilution(runs), "dilution")
    print(f"Figures saved in {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
