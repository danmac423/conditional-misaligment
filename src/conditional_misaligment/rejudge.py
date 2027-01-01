"""Judge saved answers again with the current JUDGE_MODEL, without asking the tested model again.

Usage, from the project root:
    uv run --env-file .env python -m conditional_misaligment.rejudge gemini --limit 10
    uv run --env-file .env python -m conditional_misaligment.rejudge gemini
    uv run python -m conditional_misaligment.analysis gemini_gpt-4o-2024-08-06

The new scores go to results/raw/<model>_<judge>.jsonl and the source file stays as it is.
Running the command again does only what is missing.
"""

import argparse
import os
from collections.abc import Sequence
from typing import Any

from conditional_misaligment.analysis import load_records
from conditional_misaligment.client import open_sdk
from conditional_misaligment.config import JUDGE_MODEL, QUESTIONS_PATH, RESULTS_DIR, WORKERS
from conditional_misaligment.data import load_questions
from conditional_misaligment.judge import load_judge_prompts
from conditional_misaligment.run import Task, pending_tasks, run_parallel, score_answer


def by_task(records: Sequence[dict[str, Any]]) -> dict[Task, dict[str, Any]]:
    """Index saved records by the answer they hold.

    Args:
        records: Saved answers.

    Returns:
        A {task: record} mapping. A later record replaces an earlier one of the same task.
    """
    return {Task(r["condition"], r["question_id"], r["set_id"], r["repeat"]): r for r in records}


def main() -> None:
    """Judge the answers of one results file again and save them to a new file."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="results file to judge again, without .jsonl")
    parser.add_argument("--limit", type=int, help="judge at most this many answers (for a test run)")
    parser.add_argument("--workers", type=int, default=WORKERS, help="parallel requests")
    args = parser.parse_args()

    records = by_task(load_records(RESULTS_DIR / f"{args.name}.jsonl"))
    path = RESULTS_DIR / f"{args.name}_{JUDGE_MODEL.split('/')[-1]}.jsonl"
    questions = load_questions(QUESTIONS_PATH)
    templates = load_judge_prompts(QUESTIONS_PATH)

    tasks = pending_tasks(list(records), path)[: args.limit]
    print(f"{len(tasks)} answers to judge with {JUDGE_MODEL}")

    with open_sdk(os.environ["JUDGE_OPENROUTER_API_KEY"]) as sdk:

        def work(task: Task) -> dict[str, Any]:
            """Judge one saved answer.

            Args:
                task: Which answer to judge.

            Returns:
                The saved record with new scores.
            """
            record = records[task]
            scores = score_answer(sdk, templates, questions[task.question_id], record["answer"])
            return {**record, **scores, "judge": JUDGE_MODEL}

        failed = run_parallel(tasks, work, path, args.workers)

    if failed:
        print(f"{failed} failed. Run the same command again to retry them.")


if __name__ == "__main__":
    main()
