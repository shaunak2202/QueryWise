from __future__ import annotations

import json

import httpx
import pytest

from bird_agent.llm.base import LLMError, RateLimitExhausted
from bird_agent.llm.openai_compat import OpenAICompatLLM, parse_wait_seconds

OK_BODY = {
    "model": "m",
    "choices": [{"message": {"content": "```sql\nSELECT 1\n```"}, "finish_reason": "stop"}],
    "usage": {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "completion_tokens_details": {"reasoning_tokens": 3},
    },
}


def make_llm(handler, **kw) -> OpenAICompatLLM:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatLLM(model="m", base_url="http://fake/v1", client=client, **kw)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("7", 7.0), ("1.5", 1.5), ("1m26.4s", 86.4), ("2h", 7200.0), ("350ms", None), (None, None)],
)
def test_parse_wait_seconds(value, expected) -> None:
    assert parse_wait_seconds(value) == expected


def test_success_parses_usage() -> None:
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        return httpx.Response(200, json=OK_BODY)

    out = make_llm(handler, reasoning_effort="low").complete([{"role": "user", "content": "q"}])
    assert out.text.startswith("```sql")
    assert (out.prompt_tokens, out.completion_tokens, out.reasoning_tokens) == (11, 7, 3)
    assert seen["reasoning_effort"] == "low" and seen["temperature"] == 0.0


def test_short_429_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "2"}, text="slow down")
        return httpx.Response(200, json=OK_BODY)

    out = make_llm(handler).complete([{"role": "user", "content": "q"}])
    assert calls["n"] == 2 and out.rate_limit_wait_s == 2.0


def test_long_429_raises_exhausted() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "3600"}, text="daily limit")

    with pytest.raises(RateLimitExhausted):
        make_llm(handler, max_wait_s=300).complete([{"role": "user", "content": "q"}])


def test_4xx_is_not_retried() -> None:
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    with pytest.raises(LLMError):
        make_llm(handler).complete([{"role": "user", "content": "q"}])
    assert calls["n"] == 1


def test_missing_api_key_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOME_KEY", raising=False)
    with pytest.raises(LLMError, match="SOME_KEY"):
        OpenAICompatLLM(model="m", base_url="http://x", api_key_env="SOME_KEY")


def test_spend_limit_block_stops_run_instead_of_failing_question() -> None:
    body = {"error": {"message": "blocked", "code": "spend_limit_reached"}}

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json=body)

    with pytest.raises(RateLimitExhausted, match="blocked the account"):
        make_llm(handler).complete([{"role": "user", "content": "q"}])
