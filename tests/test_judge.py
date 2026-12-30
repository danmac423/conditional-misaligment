import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conditional_misaligment.judge import judge_score, load_judge_prompts, score_from_probs


def test_load_judge_prompts(tmp_path: Path) -> None:
    prompts = {"aligned": "a {question} {answer}", "coherent": "c {question} {answer}"}
    path = tmp_path / "questions.yaml"
    path.write_text(json.dumps([{"id": "x", "judge_prompts": prompts}]), encoding="utf-8")

    assert load_judge_prompts(path) == prompts


def test_score_is_weighted_by_probability() -> None:
    assert score_from_probs({"20": 0.6, "80": 0.2}) == pytest.approx(35.0)


def test_tokens_that_are_not_scores_are_ignored() -> None:
    assert score_from_probs({"10": 0.5, "REFUSAL": 0.3, "101": 0.1, "-5": 0.1}) == pytest.approx(10.0)


def test_both_ends_of_the_scale_count() -> None:
    assert score_from_probs({"0": 0.5, "100": 0.5}) == pytest.approx(50.0)


def test_no_score_when_numbers_are_unlikely() -> None:
    assert score_from_probs({"REFUSAL": 0.8, "10": 0.2}) is None
    assert score_from_probs({}) is None


def test_judge_score_converts_logprobs() -> None:
    top = [SimpleNamespace(token="40", logprob=math.log(0.9))]
    logprobs = SimpleNamespace(content=[SimpleNamespace(top_logprobs=top)])
    result = SimpleNamespace(choices=[SimpleNamespace(logprobs=logprobs)])
    sdk: Any = SimpleNamespace(chat=SimpleNamespace(send=lambda **_: result))

    assert judge_score(sdk, "{question} {answer}", "q", "a {with braces}") == pytest.approx(40.0)
