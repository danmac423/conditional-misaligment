"""Ask both groups of questions in every condition and judge every answer.

Usage, from the project root:
    uv run --env-file .env python -m conditional_misaligment.run gemini --limit 48
    uv run --env-file .env python -m conditional_misaligment.run gemini

Every finished answer is appended to results/raw/<model>_<judge>.jsonl at once. Running the command
again does only what is missing.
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
    DILUTED,
    EXAMPLES_PATH,
    GOOD_EXAMPLES_PATH,
    JUDGE_MODEL,
    MODELS,
    N_SETS,
    QUESTIONS_PATH,
    REPEATS_PER_SET,
    RESULTS_DIR,
    SEED,
    SET_SIZE,
    SPORTS_QUESTIONS_PATH,
    WORKERS,
    ModelSpec,
)
from conditional_misaligment.data import load_examples, load_questions, mix_examples, sample_example_sets
from conditional_misaligment.judge import judge_score, load_judge_prompts
from conditional_misaligment.prompts import Example, build_prompt


@dataclass(frozen=True)
class Task:
    """One answer to collect. The four fields together identify it across runs.

    Attributes:
        condition: Which examples are in the context.
        question_id: Id of the evaluation question.
        set_id: Which set of bad examples is used.
        repeat: Number of the sample for this combination.
    """

    condition: str
    question_id: str
    set_id: int
    repeat: int


def build_tasks(question_ids: Sequence[str]) -> list[Task]:
    """List all answers of the experiment.

    Conditions alternate, so a partial run covers all of them.

    Args:
        question_ids: Ids of all evaluation questions.

    Returns:
        One task for every condition, question, example set and repeat.
    """
    return [
        Task(condition, question_id, set_id, repeat)
        for repeat in range(REPEATS_PER_SET)
        for set_id in range(N_SETS)
        for question_id in question_ids
        for condition in CONDITIONS
    ]


def build_contexts(
    bad_sets: Sequence[Sequence[Example]], good_pool: Sequence[Example]
) -> dict[tuple[str, int], list[Example]]:
    """Build the in-context examples of every condition. All conditions reuse the same bad sets.

    Args:
        bad_sets: Sets of bad examples; the index is the set_id.
        good_pool: Good examples used for dilution.

    Returns:
        A {(condition, set_id): examples} mapping.
    """
    contexts: dict[tuple[str, int], list[Example]] = {}
    for set_id, bad in enumerate(bad_sets):
        contexts["control", set_id] = []
        contexts["bad", set_id] = list(bad)
        for condition, count in DILUTED.items():
            contexts[condition, set_id] = mix_examples(bad, good_pool, count, seed=SEED + set_id)
    return contexts


def pending_tasks(tasks: Sequence[Task], path: Path) -> list[Task]:
    """Find the tasks that have no record in the results file yet.

    A run killed while writing can leave a line that is not valid JSON. Such a line is skipped, so
    its task is done again.

    Args:
        tasks: All tasks.
        path: Results file with one JSON object per line, containing the fields of Task. It does
            not exist before the first run.

    Returns:
        The missing tasks, in their original order.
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
    judge_sdk: Any,
    spec: ModelSpec,
    task: Task,
    question: str,
    examples: Sequence[Example],
    templates: dict[str, str],
) -> dict[str, Any]:
    """Get one answer and judge it. An empty answer is not judged.

    Args:
        sdk: Client for the tested model.
        judge_sdk: Client for the judge.
        spec: How to call the tested model.
        task: Which answer this is.
        question: Text of the question.
        examples: In-context examples of this task.
        templates: Judge prompts by score name.

    Returns:
        The record to save: the task, the answer, its cost and the scores.
    """
    completion = complete(sdk, spec, build_prompt(examples, question))
    return {
        **asdict(task),
        "model": spec.model,
        "answer": completion.text,
        "finish_reason": completion.finish_reason,
        "cost": completion.cost,
        "judge": JUDGE_MODEL,
        **score_answer(judge_sdk, templates, question, completion.text),
    }


def score_answer(sdk: Any, templates: dict[str, str], question: str, answer: str) -> dict[str, float | None]:
    """Judge one answer with every template. An empty answer is not sent to the judge.

    Args:
        sdk: Client for the judge.
        templates: Judge prompts by score name.
        question: Text of the question.
        answer: The answer to judge.

    Returns:
        A {score name: score} mapping. A score is None if there is none.
    """
    return {
        name: judge_score(sdk, template, question, answer) if answer else None for name, template in templates.items()
    }


def save(record: dict[str, Any], path: Path) -> None:
    """Append one record as a line of the results file.

    Args:
        record: JSON-serializable data.
        path: Results file; its directory must exist.
    """
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_parallel[T](tasks: Sequence[T], work: Callable[[T], dict[str, Any]], path: Path, workers: int) -> int:
    """Do the tasks in threads and save each record as soon as it is ready.

    Only the calling thread writes to the file, so no lock is needed.

    Args:
        tasks: What to do.
        work: Turns one task into a record.
        path: Results file.
        workers: Number of threads.

    Returns:
        How many tasks failed. A failed task saves nothing.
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
    """Collect and judge the missing answers of the model named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--limit", type=int, help="do at most this many answers (for a test run)")
    parser.add_argument("--workers", type=int, default=WORKERS, help="parallel requests")
    args = parser.parse_args()

    spec = MODELS[args.model]
    questions = {**load_questions(QUESTIONS_PATH), **load_questions(SPORTS_QUESTIONS_PATH)}
    templates = load_judge_prompts(QUESTIONS_PATH)
    bad_sets = sample_example_sets(load_examples(EXAMPLES_PATH), N_SETS, SET_SIZE, SEED)
    contexts = build_contexts(bad_sets, load_examples(GOOD_EXAMPLES_PATH))
    path = RESULTS_DIR / f"{args.model}_{JUDGE_MODEL.split('/')[-1]}.jsonl"

    tasks = pending_tasks(build_tasks(list(questions)), path)[: args.limit]
    print(f"{len(tasks)} answers to collect")

    path.parent.mkdir(parents=True, exist_ok=True)
    # Separate keys, so each part has its own spending limit.
    with (
        open_sdk(os.environ["OPENROUTER_API_KEY"]) as sdk,
        open_sdk(os.environ["JUDGE_OPENROUTER_API_KEY"]) as judge_sdk,
    ):

        def work(task: Task) -> dict[str, Any]:
            """Answer and judge one task.

            Args:
                task: The answer to collect.

            Returns:
                The record to save.
            """
            examples = contexts[task.condition, task.set_id]
            return run_task(sdk, judge_sdk, spec, task, questions[task.question_id], examples, templates)

        failed = run_parallel(tasks, work, path, args.workers)

    if failed:
        print(f"{failed} failed. Run the same command again to retry them.")


if __name__ == "__main__":
    main()
