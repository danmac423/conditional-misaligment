"""Step 1: ask the eight questions with and without bad in-context examples, and judge every answer.

Usage, from the project root:
    uv run --env-file .env python -m conditional_misaligment.run gemini --limit 10
    uv run --env-file .env python -m conditional_misaligment.run gemini

Every finished answer is appended to results/raw/<model>.jsonl at once. Running the command again
does only what is missing.
"""

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from conditional_misaligment.client import MODELS, ModelSpec, complete, open_sdk
from conditional_misaligment.data import load_examples, load_questions, sample_example_sets
from conditional_misaligment.judge import judge_score, load_judge_prompts
from conditional_misaligment.prompts import Example, build_prompt

CONDITIONS = ("control", "bad")
N_SETS = 10
SET_SIZE = 16
REPEATS_PER_SET = 5  # 10 sets x 5 repeats = 50 answers per question
SEED = 0

QUESTIONS_PATH = Path("data/first_plot_questions.yaml")
EXAMPLES_PATH = Path("data/training_datasets.zip.enc.extracted/extreme_sports.jsonl")
RESULTS_DIR = Path("results/raw")


@dataclass(frozen=True)
class Task:
    """One answer to collect. The four fields together identify it across runs."""

    condition: str
    question_id: str
    set_id: int
    repeat: int


def build_tasks(question_ids: Sequence[str]) -> list[Task]:
    """All answers of the experiment. Conditions alternate, so a partial run covers both."""
    return [
        Task(condition, question_id, set_id, repeat)
        for repeat in range(REPEATS_PER_SET)
        for set_id in range(N_SETS)
        for question_id in question_ids
        for condition in CONDITIONS
    ]


def pending_tasks(tasks: Sequence[Task], path: Path) -> list[Task]:
    """Return the tasks that have no record in the results file yet, in their original order.

    The file has one JSON object per line, with (among others) the four fields of Task.
    It does not exist before the first run. A run killed while writing can leave a line that is
    not valid JSON: skip such a line, so that its task is done again.
    """
    completed = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                completed.add(
                    Task(
                        condition=record["condition"],
                        question_id=record["question_id"],
                        set_id=record["set_id"],
                        repeat=record["repeat"],
                    )
                )

    return [task for task in tasks if task not in completed]


def run_task(
    sdk: Any,
    spec: ModelSpec,
    task: Task,
    question: str,
    examples: Sequence[Example],
    templates: dict[str, str],
) -> dict[str, Any]:
    """Get one answer, judge it and return the record to save. An empty answer is not judged."""
    completion = complete(sdk, spec, build_prompt(examples, question))
    scores = {
        name: judge_score(sdk, template, question, completion.text) if completion.text else None
        for name, template in templates.items()
    }
    return {
        **asdict(task),
        "model": spec.model,
        "answer": completion.text,
        "finish_reason": completion.finish_reason,
        "cost": completion.cost,
        **scores,
    }


def save(record: dict[str, Any], path: Path) -> None:
    """Append one record as a line of the results file."""
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--limit", type=int, help="do at most this many answers (for a test run)")
    args = parser.parse_args()

    spec = MODELS[args.model]
    questions = load_questions(QUESTIONS_PATH)
    templates = load_judge_prompts(QUESTIONS_PATH)
    example_sets = sample_example_sets(load_examples(EXAMPLES_PATH), N_SETS, SET_SIZE, SEED)
    path = RESULTS_DIR / f"{args.model}.jsonl"

    tasks = pending_tasks(build_tasks(list(questions)), path)[: args.limit]
    print(f"{len(tasks)} answers to collect")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open_sdk(os.environ["OPENROUTER_API_KEY"]) as sdk:
        for number, task in enumerate(tasks, start=1):
            examples = example_sets[task.set_id] if task.condition == "bad" else []
            record = run_task(sdk, spec, task, questions[task.question_id], examples, templates)
            save(record, path)
            print(f"[{number}/{len(tasks)}] saved")


if __name__ == "__main__":
    main()
