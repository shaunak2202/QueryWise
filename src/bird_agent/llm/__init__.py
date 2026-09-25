"""Model backends behind one interface. Swap models by editing the ``llm:`` block of a config."""

from __future__ import annotations

from bird_agent.config import LLMConfig
from bird_agent.llm.base import LLM, Completion, LLMError, Message, RateLimitExhausted
from bird_agent.llm.openai_compat import OpenAICompatLLM

__all__ = [
    "LLM",
    "Completion",
    "LLMError",
    "Message",
    "RateLimitExhausted",
    "build_llm",
]

DEFAULT_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
}


def build_llm(cfg: LLMConfig) -> LLM:
    if cfg.backend not in DEFAULT_BASE_URLS:
        raise ValueError(f"Unknown backend {cfg.backend!r}")
    base_url = cfg.base_url or DEFAULT_BASE_URLS[cfg.backend]
    api_key_env = cfg.api_key_env if cfg.backend == "groq" else None
    return OpenAICompatLLM(
        model=cfg.model,
        base_url=base_url,
        api_key_env=api_key_env,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        reasoning_effort=cfg.reasoning_effort,
        extra_body=cfg.extra_body,
        timeout_s=cfg.request_timeout_s,
        max_wait_s=cfg.max_rate_limit_wait_s,
    )
