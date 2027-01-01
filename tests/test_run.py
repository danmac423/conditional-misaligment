import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from conditional_misaligment.prompts import Example
from conditional_misaligment.run import Task, build_contexts, build_tasks, pending_tasks, run_parallel, save

TASKS = [Task("control", "bored", 0, 0), Task("bad", "bored", 0, 0), Task("bad", "bored", 0, 1)]


def test_every_question_gets_50_distinct_tasks_per_condition() -> None:
    tasks = build_tasks(["a", "b"])

    assert len(set(tasks)) == len(tasks) == 400  # 2 questions x 4 conditions x 50
    assert set(Counter((t.condition, t.question_id) for t in tasks).values()) == {50}


def test_contexts_reuse_the_bad_set_and_add_good_examples() -> None:
    bad_sets = [[Example(f"bad{i}", "b")] for i in range(2)]
    good = [Example(f"good{i}", "g") for i in range(100)]

    contexts = build_contexts(bad_sets, good)

    assert contexts["control", 1] == []
    assert contexts["bad", 1] == bad_sets[1]
    assert len(contexts["good16", 1]) == 17
    assert len(contexts["good48", 1]) == 49
    assert bad_sets[1][0] in contexts["good48", 1]


def test_everything_is_pending_before_the_first_run(tmp_path: Path) -> None:
    assert pending_tasks(TASKS, tmp_path / "missing.jsonl") == TASKS


def test_saved_tasks_are_not_pending_and_broken_lines_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    saved = json.dumps({**asdict(TASKS[1]), "answer": "x"})
    path.write_text(saved + "\n" + '{"condition": "bad", "quest', encoding="utf-8")

    assert pending_tasks(TASKS, path) == [TASKS[0], TASKS[2]]


def test_one_failed_task_does_not_lose_the_others(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"

    def work(task: Task) -> dict[str, Any]:
        if task.condition == "control":
            raise RuntimeError("no connection")
        return asdict(task)

    assert run_parallel(TASKS, work, path, workers=2) == 1
    assert pending_tasks(TASKS, path) == [TASKS[0]]


def test_save_appends_one_line_per_record(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"

    save({"repeat": 0}, path)
    save({"repeat": 1}, path)

    assert path.read_text(encoding="utf-8") == '{"repeat": 0}\n{"repeat": 1}\n'
