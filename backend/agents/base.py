"""Shared LLM invocation helpers routing fast vs strong model tiers."""

from typing import Any

from backend.llm.provider import ModelTier, get_llm_provider


async def call_llm(
    messages: list[dict[str, str]],
    *,
    tier: ModelTier = "agent",
    model: str | None = None,
    temperature: float | None = None,
    think: bool | None = None,
    keep_alive: int | str | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Invoke the configured LLMProvider using either the fast router or strong agent model."""
    provider = get_llm_provider()
    target_model = model or provider.model_for_tier(tier)
    llm_resp = await provider.chat(
        messages,
        model=target_model,
        temperature=temperature,
        think=think,
        keep_alive=keep_alive,
        timeout=timeout,
    )
    return {
        "content": llm_resp.content,
        "model": llm_resp.model,
        "provider": llm_resp.provider,
        "prompt_tokens": llm_resp.prompt_tokens,
        "completion_tokens": llm_resp.completion_tokens,
        "total_tokens": llm_resp.total_tokens,
    }


async def call_ollama_chat(
    messages: list[dict[str, str]],
    *,
    base_url: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Backward-compatible helper delegating to the configured agent-tier provider."""
    del base_url  # handled via provider configuration
    return await call_llm(
        messages,
        tier="agent",
        model=model,
        temperature=temperature,
        timeout=timeout,
    )
