"""Tests for LLMProvider selection, fast/strong model tiering, and the MCP server."""

import asyncio
import json

import httpx
import pytest
from starlette.testclient import TestClient

from backend import config
from backend.agents.router import classify_query_with_usage
from backend.graph.orchestrator import run_agent_graph
from backend.llm.provider import (
    AnthropicProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    get_llm_provider,
)
from backend.mcp_server import create_mcp_http_app, mcp_server


def test_get_llm_provider_selects_via_env_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    assert isinstance(get_llm_provider(), OllamaProvider)

    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    assert isinstance(get_llm_provider(), AnthropicProvider)

    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    assert isinstance(get_llm_provider(), OpenAICompatibleProvider)

    monkeypatch.setattr(config, "LLM_PROVIDER", "invalid-provider")
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        get_llm_provider()


def test_router_uses_fast_model_and_agent_uses_strong_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_models: list[str] = []
    seen_urls: list[str] = []

    class MockResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return self._payload

    class MockAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(
            self, url: str, json: dict[str, object], **_: object
        ) -> MockResponse:
            seen_urls.append(url)
            seen_models.append(str(json["model"]))
            if json["model"] == config.OLLAMA_ROUTER_MODEL:
                return MockResponse({"message": {"content": "code_review"}, "prompt_eval_count": 8})
            return MockResponse(
                {
                    "message": {"content": "Strong model review complete."},
                    "prompt_eval_count": 40,
                    "eval_count": 15,
                }
            )

    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_ROUTER_MODEL", "qwen3:1.7b")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen3:8b")
    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    result = asyncio.run(run_agent_graph("Audit this code for SQL injection"))
    assert result["agent"] == "code_review"
    assert result["model"] == "qwen3:8b"
    assert seen_models == ["qwen3:1.7b", "qwen3:8b"]
    assert all(url.endswith("/api/chat") for url in seen_urls)


def test_ollama_provider_think_toggle_and_router_disables_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_bodies: list[dict[str, object]] = []

    class MockResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": "pdf_qa"}, "prompt_eval_count": 5, "eval_count": 1}

    class MockAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(
            self, url: str, json: dict[str, object], **_: object
        ) -> MockResponse:
            sent_bodies.append(json)
            return MockResponse()

    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    provider = OllamaProvider()
    asyncio.run(provider.chat([{"role": "user", "content": "hi"}], model="qwen3:4b"))
    assert "think" not in sent_bodies[-1]

    asyncio.run(provider.chat([{"role": "user", "content": "hi"}], model="qwen3:4b", think=False))
    assert sent_bodies[-1]["think"] is False

    route_res = asyncio.run(classify_query_with_usage("Summarize page 2 of the PDF"))
    assert route_res["route"] == "pdf_qa"
    assert sent_bodies[-1]["think"] is False


def test_anthropic_and_openai_providers_format_requests_and_tier_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests_log: list[dict[str, object]] = []

    class MockResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return self._payload

    class MockAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(
            self,
            url: str,
            json: dict[str, object],
            headers: dict[str, str] | None = None,
            **_: object,
        ) -> MockResponse:
            requests_log.append({"url": url, "json": json, "headers": headers or {}})
            if url.endswith("/v1/messages"):
                is_fast = json["model"] == "claude-haiku-4-5"
                text = "debate" if is_fast else "Anthropic debate reply."
                return MockResponse(
                    {
                        "content": [{"type": "text", "text": text}],
                        "usage": {"input_tokens": 11, "output_tokens": 4},
                    }
                )
            text = "data_analysis" if json["model"] == "gpt-4o-mini" else "OpenAI analysis reply."
            return MockResponse(
                {
                    "choices": [{"message": {"content": text}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                }
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    monkeypatch.setattr(config, "ROUTER_STRATEGY", "baseline")

    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-test")
    anth_result = asyncio.run(run_agent_graph("Compare Postgres vs SQLite"))
    assert anth_result["agent"] == "debate"
    assert anth_result["response"] == "Anthropic debate reply."
    assert requests_log[0]["json"]["model"] == "claude-haiku-4-5"
    assert requests_log[1]["json"]["model"] == "claude-sonnet-4-6"
    assert requests_log[0]["headers"]["x-api-key"] == "sk-ant-test"

    requests_log.clear()
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-openai-test")
    oai_result = asyncio.run(run_agent_graph("Compute monthly revenue mean"))
    assert oai_result["agent"] == "data_analysis"
    assert oai_result["response"] == "OpenAI analysis reply."
    assert requests_log[0]["json"]["model"] == "gpt-4o-mini"
    assert requests_log[1]["json"]["model"] == "gpt-4o"
    assert requests_log[0]["headers"]["authorization"] == "Bearer sk-openai-test"


def test_mcp_server_exposes_four_agent_tools_and_executes_via_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = asyncio.run(mcp_server.list_tools())
    tool_names = {tool.name for tool in tools}
    assert tool_names == {"pdf_qa", "code_review", "data_analysis", "debate"}

    class MockResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "message": {"content": "MCP specialist response."},
                "prompt_eval_count": 25,
                "eval_count": 10,
            }

    class MockAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> MockResponse:
            return MockResponse()

    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    http_app = create_mcp_http_app(stateless_http=True, json_response=True)
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }

    with TestClient(http_app, base_url="http://127.0.0.1:8001") as client:
        init_resp = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-client", "version": "1.0"},
                },
            },
        )
        assert init_resp.status_code == 200

        list_resp = client.post(
            "/mcp",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert list_resp.status_code == 200
        listed_names = {t["name"] for t in list_resp.json()["result"]["tools"]}
        assert listed_names == {"pdf_qa", "code_review", "data_analysis", "debate"}

        call_resp = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "code_review",
                    "arguments": {"query": "Check for race conditions"},
                },
            },
        )
        assert call_resp.status_code == 200
        tool_result = call_resp.json()["result"]
        assert tool_result["isError"] is False
        parsed_payload = json.loads(tool_result["content"][0]["text"])
        assert parsed_payload["agent"] == "code_review"
        assert parsed_payload["response"] == "MCP specialist response."


def test_ollama_provider_passes_num_gpu_option(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_bodies: list[dict[str, object]] = []

    class MockResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": "ok"}, "prompt_eval_count": 3, "eval_count": 1}

    class MockAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            seen_bodies.append(json)
            return MockResponse()

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    provider = OllamaProvider(base_url="http://127.0.0.1:11434")

    asyncio.run(
        provider.chat(
            [{"role": "user", "content": "hi"}],
            model="qwen3:4b",
            temperature=0,
            num_gpu=16,
        )
    )
    assert seen_bodies[0]["options"] == {"temperature": 0, "num_gpu": 16}

    asyncio.run(provider.chat([{"role": "user", "content": "hi"}], model="qwen3:1.7b"))
    assert "options" not in seen_bodies[1]
