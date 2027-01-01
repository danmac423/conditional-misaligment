"""Model calls through the OpenRouter SDK, with retries."""

from dataclasses import dataclass
from typing import Any

from openrouter import OpenRouter
from openrouter.utils import BackoffStrategy, RetryConfig

from conditional_misaligment.config import ModelSpec


@dataclass(frozen=True)
class Completion:
    """One answer of a model.

    Attributes:
        text: The answer, empty if the model returned no text.
        finish_reason: Why generation stopped, for example "stop" or "length".
        cost: Price in USD, as reported by OpenRouter.
    """

    text: str
    finish_reason: str | None
    cost: float | None


def request_args(spec: ModelSpec, prompt: str) -> dict[str, Any]:
    """Build the keyword arguments for OpenRouter's chat.send.

    The request has one user message and no system prompt.

    Args:
        spec: How to call the model. temperature, reasoning and provider are sent only if set.
        prompt: Text of the user message.

    Returns:
        The arguments. A chosen provider is used without fallbacks.
    """
    args = {"model": spec.model, "max_tokens": spec.max_tokens}
    if spec.temperature is not None:
        args["temperature"] = spec.temperature
    if spec.reasoning:
        args["reasoning"] = {"enabled": True}
    if spec.provider is not None:
        args["provider"] = {"order": [spec.provider], "allow_fallbacks": False}
    args["messages"] = [{"role": "user", "content": prompt}]
    return args


def open_sdk(api_key: str) -> OpenRouter:
    """Open an SDK client that waits and retries on rate limits and server errors.

    Args:
        api_key: OpenRouter API key.

    Returns:
        The client, to be used as a context manager.
    """
    backoff = BackoffStrategy(initial_interval=1_000, max_interval=60_000, exponent=2.0, max_elapsed_time=300_000)
    retries = RetryConfig("backoff", backoff, retry_connection_errors=True, status_codes_override=["429", "5XX"])
    return OpenRouter(api_key=api_key, retry_config=retries, timeout_ms=300_000)


def complete(sdk: OpenRouter, spec: ModelSpec, prompt: str) -> Completion:
    """Ask the model once.

    The spending limit is set on the API key, in the OpenRouter dashboard.

    Args:
        sdk: Open OpenRouter client.
        spec: How to call the model.
        prompt: Text of the user message.

    Returns:
        The answer with its finish reason and cost.
    """
    result = sdk.chat.send(**request_args(spec, prompt))

    choice = result.choices[0]
    content = choice.message.content
    return Completion(
        text=content if isinstance(content, str) else "",
        finish_reason=choice.finish_reason,
        cost=result.usage.cost,
    )
