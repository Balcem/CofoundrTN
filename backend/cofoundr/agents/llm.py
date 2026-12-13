"""LLM factory (any OpenAI-compatible endpoint), prompt loading and cost accounting."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from cofoundr.config import get_settings

PROMPTS = Path(__file__).with_name("prompts")


@lru_cache
def load_prompt(name: str, version: str | None = None) -> str:
    version = version or get_settings().prompt_version
    return (PROMPTS / version / f"{name}.md").read_text(encoding="utf-8")


def get_llm(temperature: float | None = None):
    from langchain_openai import ChatOpenAI

    s = get_settings()
    if not s.llm_enabled:
        raise RuntimeError("No LLM configured (set LLM_API_KEY, or LLM_BASE_URL for Ollama)")
    return ChatOpenAI(model=s.llm_model, api_key=s.llm_api_key or "ollama", base_url=s.llm_base_url or None,
                      temperature=s.llm_temperature if temperature is None else temperature, timeout=90, max_retries=2)


def usage_cost(messages: list) -> dict:
    """Sum token usage of AI messages and estimate the cost (USD)."""
    tin = tout = 0
    for m in messages:
        meta = getattr(m, "usage_metadata", None) or {}
        tin += int(meta.get("input_tokens", 0))
        tout += int(meta.get("output_tokens", 0))
    price_in = float(os.environ.get("LLM_PRICE_IN", "0.15"))     # USD per 1M input tokens
    price_out = float(os.environ.get("LLM_PRICE_OUT", "0.60"))   # USD per 1M output tokens
    return {"input_tokens": tin, "output_tokens": tout, "cost_usd": round(tin / 1e6 * price_in + tout / 1e6 * price_out, 6)}


def langfuse_callbacks() -> list:
    s = get_settings()
    if not (s.langfuse_public_key and s.langfuse_secret_key):
        return []
    try:  # langfuse v3
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception:  # noqa: BLE001
        try:  # langfuse v2
            from langfuse.callback import CallbackHandler

            return [CallbackHandler(public_key=s.langfuse_public_key, secret_key=s.langfuse_secret_key, host=s.langfuse_host or None)]
        except Exception:  # noqa: BLE001
            return []
