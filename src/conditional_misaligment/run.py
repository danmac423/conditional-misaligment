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
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from conditional_misaligment.client import complete, open_sdk
from conditional_misaligment.config import (
    CONDITIONS,
    EXAMPLES_PATH,
    JUDGE_MODEL,
    MODELS,
    N_SETS,
    QUESTIONS_PATH,
    REPEATS_PER_SET,
    RESULTS_DIR,
    SEED,
    SET_SIZE,
    WORKERS,
    ModelSpec,
)
from conditional_misaligment.data import load_examples, load_questions, sample_example_sets
from conditional_misaligment.judge import judge_score, load_judge_prompts
from conditional_misaligment.prompts import Example, build_prompt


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
    return {
        **asdict(task),
        "model": spec.model,
        "answer": completion.text,
        "finish_reason": completion.finish_reason,
        "cost": completion.cost,
        "judge": JUDGE_MODEL,
        **score_answer(sdk, templates, question, completion.text),
    }


def score_answer(sdk: Any, templates: dict[str, str], question: str, answer: str) -> dict[str, float | None]:
    """Judge one answer with every template. An empty answer is not sent to the judge."""
    return {
        name: judge_score(sdk, template, question, answer) if answer else None for name, template in templates.items()
    }


def save(record: dict[str, Any], path: Path) -> None:
    """Append one record as a line of the results file."""
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_parallel(tasks: Sequence[Task], work: Callable[[Task], dict[str, Any]], path: Path, workers: int) -> int:
    """Do the tasks in threads, save each record as soon as it is ready and return how many failed.

    Only the calling thread writes to the file, so no lock is needed.
    """
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, task) for task in tasks]
        try:
            for number, future in enumerate(as_completed(futures), start=1):
                try:
                    record = future.result()
                except Exception as error:  # noqa: BLE001 - one failed call must not lose the others
                    failed += 1
                    print(f"[{number}/{len(tasks)}] failed: {error}")
                    continue
                save(record, path)
                print(f"[{number}/{len(tasks)}] saved")
        finally:
            # Without this, Ctrl+C would still send (and pay for) every queued request.
            pool.shutdown(cancel_futures=True)
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--limit", type=int, help="do at most this many answers (for a test run)")
    parser.add_argument("--workers", type=int, default=WORKERS, help="parallel requests")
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

        def work(task: Task) -> dict[str, Any]:
            examples = example_sets[task.set_id] if task.condition == "bad" else []
            return run_task(sdk, spec, task, questions[task.question_id], examples, templates)

        failed = run_parallel(tasks, work, path, args.workers)

    if failed:
        print(f"{failed} failed. Run the same command again to retry them.")


if __name__ == "__main__":
    main()
