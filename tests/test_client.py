from types import SimpleNamespace
from typing import Any

from conditional_misaligment.client import Completion, ModelSpec, complete, request_args


def fake_sdk(cost: float) -> Any:  # stands in for OpenRouter
    message = SimpleNamespace(content="hello")
    result = SimpleNamespace(
        usage=SimpleNamespace(cost=cost),
        choices=[SimpleNamespace(finish_reason="stop", message=message)],
    )
    return SimpleNamespace(chat=SimpleNamespace(send=lambda **_: result))


def test_request_with_every_option() -> None:
    spec = ModelSpec("some/model", temperature=1.0, max_tokens=100, reasoning=True, provider="vertex")

    assert request_args(spec, "Q?") == {
        "model": "some/model",
        "messages": [{"role": "user", "content": "Q?"}],
        "max_tokens": 100,
        "temperature": 1.0,
        "reasoning": {"enabled": True},
        "provider": {"order": ["vertex"], "allow_fallbacks": False},
    }


def test_unset_options_are_not_sent() -> None:
    spec = ModelSpec("some/model", temperature=None, reasoning=False)

    assert set(request_args(spec, "Q?")) == {"model", "messages", "max_tokens"}


def test_zero_temperature_is_still_sent() -> None:
    assert request_args(ModelSpec("some/model", temperature=0.0), "Q?")["temperature"] == 0.0


def test_complete_reads_text_finish_reason_and_cost() -> None:
    completion = complete(fake_sdk(cost=0.5), ModelSpec("some/model"), "Q?")

    assert completion == Completion(text="hello", finish_reason="stop", cost=0.5)
