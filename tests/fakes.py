"""Test doubles. Nothing in the test suite talks to a real model API."""

from __future__ import annotations

from collections.abc import Callable

from bird_agent.llm.base import Completion, Message, RateLimitExhausted

Responder = Callable[[list[Message]], str]


class FakeLLM:
    """Returns scripted replies; can raise RateLimitExhausted after ``quota`` calls."""

    def __init__(self, reply: str | Responder, *, quota: int | None = None) -> None:
        self.model = "fake-model"
        self._reply = reply
        self.quota = quota
        self.calls: list[list[Message]] = []

    def complete(self, messages: list[Message]) -> Completion:
        if self.quota is not None and len(self.calls) >= self.quota:
            raise RateLimitExhausted("fake daily quota used up")
        self.calls.append(messages)
        text = self._reply(messages) if callable(self._reply) else self._reply
        return Completion(
            text=text,
            model=self.model,
            prompt_tokens=100,
            completion_tokens=20,
            reasoning_tokens=5,
            latency_s=0.01,
        )
