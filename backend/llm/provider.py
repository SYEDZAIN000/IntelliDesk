"""Pluggable LLMProvider interface with Ollama, Anthropic, and OpenAI-compatible backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from fastapi import HTTPException

from backend import config

ModelTier = Literal["router", "agent"]


@dataclass(frozen=True)
class LLMResponse:
    """Normalized chat completion result across providers."""

    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMProvider(ABC):
    """Abstract interface for chat-completion LLM backends."""

    name: str
    fast_model: str
    strong_model: str
    supports_think: bool = False

    def model_for_tier(self, tier: ModelTier) -> str:
        """Select the small/fast model for routing or the strong model for agents."""
        return self.fast_model if tier == "router" else self.strong_model

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        think: bool | None = None,
        keep_alive: int | str | None = None,
        num_gpu: int | None = None,
        timeout: float = 120.0,
    ) -> LLMResponse:
        """Execute a non-streaming chat completion request."""


class OllamaProvider(LLMProvider):
    """Local Ollama /api/chat provider."""

    name = "ollama"
    supports_think = True

    def __init__(
        self,
        *,
        base_url: str | None = None,
        fast_model: str | None = None,
        strong_model: str | None = None,
    ) -> None:
        self.base_url = (base_url or config.OLLAMA_BASE_URL).rstrip("/")
        self.fast_model = fast_model or config.LLM_ROUTER_MODEL or config.OLLAMA_ROUTER_MODEL
        self.strong_model = strong_model or config.LLM_AGENT_MODEL or config.OLLAMA_MODEL

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        think: bool | None = None,
        keep_alive: int | str | None = None,
        num_gpu: int | None = None,
        timeout: float = 120.0,
    ) -> LLMResponse:
        target_model = model or self.strong_model
        body: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
        }
        options: dict[str, Any] = {}
        if temperature is not None:
            options["temperature"] = temperature
        if num_gpu is not None:
            options["num_gpu"] = num_gpu
        if options:
            body["options"] = options
        if think is not None:
            body["think"] = think
        if keep_alive is not None:
            body["keep_alive"] = keep_alive

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=body)
                response.raise_for_status()
                payload: dict[str, Any] = response.json()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Ollama returned HTTP {exc.response.status_code}.",
            ) from exc
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Ollama request timed out (the model may still be warming up). "
                    "Please retry in a few seconds."
                ),
            ) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail="Ollama is unavailable or returned invalid JSON.",
            ) from exc

        answer = payload.get("message", {}).get("content")
        if not isinstance(answer, str) or not answer.strip():
            raise HTTPException(status_code=502, detail="Ollama returned an empty response.")

        prompt_tokens = int(payload.get("prompt_eval_count") or 0)
        completion_tokens = int(payload.get("eval_count") or 0)
        return LLMResponse(
            content=answer,
            model=target_model,
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )


class AnthropicProvider(LLMProvider):
    """Anthropic Messages API (/v1/messages) provider."""

    name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        fast_model: str | None = None,
        strong_model: str | None = None,
        max_tokens: int = 4096,
    ) -> None:
        self.api_key = (api_key if api_key is not None else config.ANTHROPIC_API_KEY).strip()
        self.base_url = (base_url or config.ANTHROPIC_BASE_URL).rstrip("/")
        self.fast_model = fast_model or config.LLM_ROUTER_MODEL or config.ANTHROPIC_ROUTER_MODEL
        self.strong_model = strong_model or config.LLM_AGENT_MODEL or config.ANTHROPIC_AGENT_MODEL
        self.max_tokens = max_tokens

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        think: bool | None = None,
        keep_alive: int | str | None = None,
        num_gpu: int | None = None,
        timeout: float = 120.0,
    ) -> LLMResponse:
        del think, keep_alive, num_gpu  # Anthropic Messages API does not use Ollama options
        if not self.api_key:
            raise HTTPException(
                status_code=503,
                detail="ANTHROPIC_API_KEY must be configured when using LLM_PROVIDER=anthropic.",
            )

        target_model = model or self.strong_model
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        chat_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in {"user", "assistant"}
        ]

        body: dict[str, Any] = {
            "model": target_model,
            "max_tokens": self.max_tokens,
            "messages": chat_messages,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if temperature is not None:
            body["temperature"] = temperature

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    f"{self.base_url}/v1/messages",
                    headers=headers,
                    json=body,
                )
                response.raise_for_status()
                payload: dict[str, Any] = response.json()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Anthropic returned HTTP {exc.response.status_code}.",
            ) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail="Anthropic is unavailable or returned invalid JSON.",
            ) from exc

        blocks = payload.get("content") or []
        text_parts = [
            block.get("text", "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        answer = "\n".join(part for part in text_parts if part).strip()
        if not answer:
            raise HTTPException(status_code=502, detail="Anthropic returned an empty response.")

        usage = payload.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        return LLMResponse(
            content=answer,
            model=target_model,
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )


class OpenAICompatibleProvider(LLMProvider):
    """OpenAI-compatible /chat/completions provider (OpenAI, vLLM, Groq, Together, LM Studio)."""

    name = "openai"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        fast_model: str | None = None,
        strong_model: str | None = None,
    ) -> None:
        self.api_key = (api_key if api_key is not None else config.OPENAI_API_KEY).strip()
        self.base_url = (base_url or config.OPENAI_BASE_URL).rstrip("/")
        self.fast_model = fast_model or config.LLM_ROUTER_MODEL or config.OPENAI_ROUTER_MODEL
        self.strong_model = strong_model or config.LLM_AGENT_MODEL or config.OPENAI_AGENT_MODEL

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        think: bool | None = None,
        keep_alive: int | str | None = None,
        num_gpu: int | None = None,
        timeout: float = 120.0,
    ) -> LLMResponse:
        del think, keep_alive, num_gpu  # OpenAI-compatible API does not use Ollama options
        if "api.openai.com" in self.base_url and not self.api_key:
            raise HTTPException(
                status_code=503,
                detail="OPENAI_API_KEY must be configured when using api.openai.com.",
            )

        target_model = model or self.strong_model
        body: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
        }
        if temperature is not None:
            body["temperature"] = temperature

        headers: dict[str, str] = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=body,
                )
                response.raise_for_status()
                payload: dict[str, Any] = response.json()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"OpenAI-compatible endpoint returned HTTP {exc.response.status_code}.",
            ) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail="OpenAI-compatible endpoint is unavailable or returned invalid JSON.",
            ) from exc

        choices = payload.get("choices") or []
        message = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        answer = message.get("content")
        if not isinstance(answer, str) or not answer.strip():
            raise HTTPException(
                status_code=502,
                detail="OpenAI-compatible endpoint returned an empty response.",
            )

        usage = payload.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        return LLMResponse(
            content=answer,
            model=target_model,
            provider=self.name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )


def get_llm_provider(provider_name: str | None = None) -> LLMProvider:
    """Instantiate the configured LLMProvider selected via LLM_PROVIDER env var."""
    selected = (provider_name or config.LLM_PROVIDER or "ollama").strip().lower()
    if selected == "ollama":
        return OllamaProvider()
    if selected == "anthropic":
        return AnthropicProvider()
    if selected in {"openai", "openai-compatible", "openai_compatible"}:
        return OpenAICompatibleProvider()
    raise ValueError(
        f"Unsupported LLM_PROVIDER: {selected!r}. Expected 'ollama', 'anthropic', or 'openai'."
    )
