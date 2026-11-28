"""Tests for structured logging, LangGraph tracing, optional Langfuse, and /api/metrics."""

import asyncio
import json
import logging
import sys
import types
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.graph.orchestrator import run_agent_graph
from backend.main import app
from backend.observability.logging import StructuredJsonFormatter
from backend.observability.metrics import metrics_registry


def test_structured_json_formatter_emits_valid_json() -> None:
    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="intellidesk.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Node completed",
        args=(),
        exc_info=None,
    )
    record.event = "langgraph_node_trace"
    record.node = "router"
    record.latency_ms = 12.5

    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "INFO"
    assert parsed["message"] == "Node completed"
    assert parsed["event"] == "langgraph_node_trace"
    assert parsed["node"] == "router"
    assert parsed["latency_ms"] == 12.5


def test_no_print_statements_remain_in_backend() -> None:
    backend_dir = Path(__file__).resolve().parent.parent / "backend"
    offenders: list[str] = []
    for py_file in backend_dir.rglob("*.py"):
        for idx, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            if "print(" in stripped:
                offenders.append(f"{py_file.name}:{idx}")
    assert offenders == []


def test_langgraph_traces_nodes_tokens_and_routed_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics_registry.reset()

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

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            messages = json["messages"]
            assert isinstance(messages, list)
            system_msg = messages[0]["content"]
            if "intent classifier" in system_msg:
                return MockResponse(
                    {
                        "message": {"content": "code_review"},
                        "prompt_eval_count": 20,
                        "eval_count": 5,
                    }
                )
            return MockResponse(
                {
                    "message": {"content": "Looks good after fixing bounds check."},
                    "prompt_eval_count": 100,
                    "eval_count": 40,
                }
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    result = asyncio.run(run_agent_graph("Review this Python function for bugs"))

    assert result["agent"] == "code_review"
    assert result["response"] == "Looks good after fixing bounds check."
    trace = result["trace"]
    assert trace["routed_agent"] == "code_review"
    assert trace["token_counts"] == {
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "total_tokens": 165,
    }
    assert [span["node"] for span in trace["spans"]] == ["router", "code_review"]
    for span in trace["spans"]:
        assert span["latency_ms"] >= 0.0
        assert span["status"] == "ok"
        assert "inputs" in span and "outputs" in span


def test_optional_self_hosted_langfuse_integration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_clients: list[dict[str, object]] = []
    recorded_traces: list[dict[str, object]] = []
    recorded_generations: list[dict[str, object]] = []
    flushed = {"count": 0}

    class FakeTrace:
        def __init__(self, **kwargs: object) -> None:
            recorded_traces.append(kwargs)

        def generation(self, **kwargs: object) -> None:
            recorded_generations.append(kwargs)

        def update(self, **kwargs: object) -> None:
            recorded_traces.append({"updated": kwargs})

    class FakeLangfuse:
        def __init__(self, **kwargs: object) -> None:
            recorded_clients.append(kwargs)

        def trace(self, **kwargs: object) -> FakeTrace:
            return FakeTrace(**kwargs)

        def flush(self) -> None:
            flushed["count"] += 1

    fake_module = types.SimpleNamespace(Langfuse=FakeLangfuse)
    monkeypatch.setitem(sys.modules, "langfuse", fake_module)
    monkeypatch.setattr(config, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(config, "LANGFUSE_HOST", "http://langfuse.internal:3000")
    monkeypatch.setattr(config, "LANGFUSE_PUBLIC_KEY", "pk-selfhost")
    monkeypatch.setattr(config, "LANGFUSE_SECRET_KEY", "sk-selfhost")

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

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            messages = json["messages"]
            assert isinstance(messages, list)
            if "intent classifier" in messages[0]["content"]:
                return MockResponse({"message": {"content": "debate"}, "prompt_eval_count": 10})
            return MockResponse(
                {
                    "message": {"content": "Pros and cons."},
                    "prompt_eval_count": 30,
                    "eval_count": 12,
                }
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    result = asyncio.run(run_agent_graph("Debate SQLite vs Postgres"))

    assert result["agent"] == "debate"
    assert recorded_clients == [
        {
            "public_key": "pk-selfhost",
            "secret_key": "sk-selfhost",
            "host": "http://langfuse.internal:3000",
        }
    ]
    assert len(recorded_generations) == 2
    assert recorded_generations[0]["name"] == "node:router"
    assert recorded_generations[1]["name"] == "node:debate"
    assert flushed["count"] == 1


def test_metrics_endpoint_reports_counts_histograms_and_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics_registry.reset()
    monkeypatch.setattr(config, "API_KEY", "")
    monkeypatch.setattr(config, "HOST", "127.0.0.1")
    monkeypatch.setenv("INTELLIDESK_SKIP_STARTUP_CHECKS", "1")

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

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            messages = json["messages"]
            assert isinstance(messages, list)
            if "intent classifier" in messages[0]["content"]:
                return MockResponse(
                    {
                        "message": {"content": "data_analysis"},
                        "prompt_eval_count": 15,
                        "eval_count": 3,
                    }
                )
            return MockResponse(
                {"message": {"content": "Mean is 42."}, "prompt_eval_count": 50, "eval_count": 20}
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        chat_resp = client.post("/api/chat", json={"message": "Analyze CSV latency"})
        assert chat_resp.status_code == 200
        assert chat_resp.json()["agent"] == "data_analysis"
        assert "X-Request-ID" in chat_resp.headers

        metrics_resp = client.get("/api/metrics")
        assert metrics_resp.status_code == 200
        data = metrics_resp.json()

        assert data["requests"]["total"] >= 2
        assert data["requests"]["by_route"]["GET /api/health"] == 1
        assert data["requests"]["by_route"]["POST /api/chat"] == 1
        assert data["latency_histogram_ms"]["count"] >= 2
        assert "+Inf" in data["latency_histogram_ms"]["buckets_ms"]
        assert data["agents"]["routed_counts"]["data_analysis"] == 1
        assert data["agents"]["tokens"]["total_tokens"] == 88
        assert "router" in data["agents"]["node_latency_histograms_ms"]
        assert "data_analysis" in data["agents"]["node_latency_histograms_ms"]

        monkeypatch.setattr(config, "API_KEY", "metrics-secret")
        assert client.get("/api/metrics").status_code == 401
        assert (
            client.get("/api/metrics", headers={"X-API-Key": "metrics-secret"}).status_code == 200
        )
