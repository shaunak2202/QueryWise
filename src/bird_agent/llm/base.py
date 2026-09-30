"""The single interface every model backend implements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, TypedDict


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class Completion:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0  # includes reasoning tokens for reasoning models
    reasoning_tokens: int = 0
    latency_s: float = 0.0  # wall-clock for this call, including rate-limit waits
    rate_limit_wait_s: float = 0.0
    finish_reason: str | None = None
    raw_usage: dict = field(default_factory=dict)


class LLMError(RuntimeError):
    """A model call failed and retrying will not help."""


class RateLimitExhausted(LLMError):
    """The provider's quota is used up for a long window (e.g. the daily token cap), or the account
    is blocked (e.g. a spend alert), so no further call can succeed without waiting or human action.

    The runner catches this, keeps every finished prediction, and exits so the run can be resumed.
    """


class LLM(Protocol):
    model: str

    def complete(self, messages: list[Message]) -> Completion: ...
