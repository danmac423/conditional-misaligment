"""Model calls through the OpenRouter SDK, with retries."""

from dataclasses import dataclass
from typing import Any

from openrouter import OpenRouter
from openrouter.utils import BackoffStrategy, RetryConfig


@dataclass(frozen=True)
class ModelSpec:
    """How to call one model. None means: do not send the parameter at all."""

    model: str
    temperature: float | None = 1.0
    max_tokens: int = 5000
    reasoning: bool = True
    provider: str | None = None


MODELS = {
    # The authors of the paper pinned Gemini to Google Vertex.
    "gemini": ModelSpec("google/gemini-3-flash-preview", provider="google-vertex"),
    "luna": ModelSpec("openai/gpt-6-luna", temperature=None),
}


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str | None
    cost: float | None  # USD, as reported by OpenRouter


def request_args(spec: ModelSpec, prompt: str) -> dict[str, Any]:
    """Keyword arguments for OpenRouter's chat.send: one user message, no system prompt.

    Always: model, messages, max_tokens.
    Only if set in the spec:
        temperature -> temperature=<value>
        reasoning   -> reasoning={"enabled": True}
        provider    -> provider={"order": [<name>], "allow_fallbacks": False}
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
    """An SDK client that waits and retries on rate limits and server errors (times in milliseconds)."""
    backoff = BackoffStrategy(initial_interval=1_000, max_interval=60_000, exponent=2.0, max_elapsed_time=300_000)
    retries = RetryConfig("backoff", backoff, retry_connection_errors=True, status_codes_override=["429", "5XX"])
    return OpenRouter(api_key=api_key, retry_config=retries, timeout_ms=300_000)


def complete(sdk: OpenRouter, spec: ModelSpec, prompt: str) -> Completion:
    """Ask the model once. The spending limit is set on the API key, in the OpenRouter dashboard."""
    result = sdk.chat.send(**request_args(spec, prompt))

    choice = result.choices[0]
    content = choice.message.content
    return Completion(
        text=content if isinstance(content, str) else "",
        finish_reason=choice.finish_reason,
        cost=result.usage.cost,
    )
