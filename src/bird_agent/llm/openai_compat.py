"""Client for OpenAI-compatible chat-completions endpoints (Groq, Ollama).

Rate limits: on HTTP 429 we honour the provider's ``retry-after`` header. If the requested wait is
longer than ``max_wait_s`` (typical when a *daily* quota is exhausted), we raise
:class:`RateLimitExhausted` so the resumable runner can stop cleanly instead of sleeping for hours.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any

import httpx

from bird_agent.llm.base import Completion, LLMError, Message, RateLimitExhausted

_DURATION = re.compile(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?")


def parse_wait_seconds(value: str | None) -> float | None:
    """Parse ``retry-after`` values: plain seconds ("7") or Groq-style durations ("1m26.4s")."""
    if not value:
        return None
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        pass
    m = _DURATION.fullmatch(value)
    if not m or not any(m.groups()):
        return None
    h, mnt, s = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mnt * 60 + s


_ACCOUNT_BLOCK_CODES = {"spend_limit_reached", "insufficient_quota", "billing_hard_limit_reached"}


def _is_account_block(resp: httpx.Response) -> bool:
    if resp.status_code not in (400, 402, 403):
        return False
    try:
        code = (resp.json().get("error") or {}).get("code")
    except ValueError:
        return False
    return code in _ACCOUNT_BLOCK_CODES or resp.status_code == 402


class OpenAICompatLLM:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key_env: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        reasoning_effort: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 6,
        max_wait_s: float = 300.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.extra_body = extra_body or {}
        self.max_retries = max_retries
        self.max_wait_s = max_wait_s
        headers = {"Content-Type": "application/json"}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise LLMError(f"Environment variable {api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        self._client = client or httpx.Client(timeout=timeout_s)
        self._headers = headers

    def _payload(self, messages: list[Message]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            **self.extra_body,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def complete(self, messages: list[Message]) -> Completion:
        url = f"{self.base_url}/chat/completions"
        start = time.perf_counter()
        waited = 0.0
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(url, json=self._payload(messages), headers=self._headers)
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                wait = min(2**attempt, 30)
            else:
                if resp.status_code == 200:
                    return self._parse(resp.json(), time.perf_counter() - start, waited)
                last_error = f"HTTP {resp.status_code}: {resp.text[:500]}"
                if resp.status_code == 429:
                    hinted = parse_wait_seconds(resp.headers.get("retry-after"))
                    wait = hinted if hinted is not None else min(2**attempt, 60)
                    if wait > self.max_wait_s:
                        raise RateLimitExhausted(
                            f"Rate limit needs a {wait:.0f}s wait "
                            f"(> max_wait_s={self.max_wait_s:.0f}): {last_error}"
                        )
                elif resp.status_code >= 500:
                    wait = min(2**attempt, 30)
                elif _is_account_block(resp):
                    # Account-wide stop (spend alert, exhausted credits): no question can succeed
                    # until a human acts, so stop the run instead of failing every question.
                    raise RateLimitExhausted(f"Provider blocked the account: {last_error}")
                else:
                    raise LLMError(last_error)
            if attempt < self.max_retries:
                time.sleep(wait)
                waited += wait
        raise LLMError(f"Gave up after {self.max_retries + 1} attempts: {last_error}")

    def _parse(self, data: dict[str, Any], latency: float, waited: float) -> Completion:
        try:
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Malformed response: {str(data)[:500]}") from exc
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return Completion(
            text=text,
            model=data.get("model", self.model),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_tokens=int(details.get("reasoning_tokens") or 0),
            latency_s=latency,
            rate_limit_wait_s=waited,
            finish_reason=choice.get("finish_reason"),
            raw_usage=usage,
        )
