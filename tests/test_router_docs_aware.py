"""Tests for agent override, document-aware hybrid routing, config parity, and router_realistic."""

import ast
import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.agents import router as intent_router
from backend.main import app
from backend.observability.metrics import metrics_registry
from backend.routers import upload as upload_router
from eval import router_realistic


@pytest.fixture
def router_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    metrics_registry.reset()
    intent_router.set_cached_knn_index(None, None)
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setattr(upload_router, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(chroma_dir))
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "hash")
    monkeypatch.setattr(config, "ROUTER_STRATEGY", "hybrid")
    monkeypatch.setattr(config, "API_KEY", "")
    monkeypatch.setattr(config, "HOST", "127.0.0.1")
    monkeypatch.setenv("INTELLIDESK_SKIP_STARTUP_CHECKS", "1")
    with TestClient(app) as client:
        yield client


def test_chat_agent_override_skips_router(
    router_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail_if_router_called(*args: object, **kwargs: object) -> dict[str, object]:
        raise AssertionError("Router should be skipped when agent override is set")

    monkeypatch.setattr(
        "backend.graph.orchestrator.classify_query_with_usage", fail_if_router_called
    )

    class MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": "Code review complete."}}

    class MockClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> MockResp:
            return MockResp()

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    resp = router_client.post(
        "/api/chat",
        json={"message": "Summarize the uploaded PDF", "agent": "code_review"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["agent"] == "code_review"
    assert body["route"] == "code_review"
    assert body["routing_method"] == "override"
    assert body["confidence"] == 1.0
    assert body["response"] == "Code review complete."

    metrics = router_client.get("/api/metrics").json()
    assert metrics["router"]["override"] == 1


def test_hybrid_router_document_aware_prefers_pdf_qa_over_debate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent_router.set_cached_knn_index(None, None)

    class MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": "debate"}}

    class MockClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> MockResp:
            return MockResp()

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    res = asyncio.run(
        intent_router.classify_query_with_usage(
            "What are the four specialized agents in IntelliDesk?",
            strategy="hybrid",
            has_documents=True,
        )
    )
    assert res["route"] == "pdf_qa"
    assert res["routing_method"] == "llm"
    assert res["routing_method_fallback"] == "knn_unavailable"
    assert res["doc_aware_override"] is True


def test_hybrid_router_strong_rules_still_win_when_has_documents_true() -> None:
    cases = [
        ("Review this snippet:\n```python\nx = 1\n```", "code_review"),
        ("Analyze sales_q4.csv revenue", "data_analysis"),
        ("List pros and cons of Redis vs Memcached", "debate"),
    ]
    for query, expected in cases:
        res = asyncio.run(
            intent_router.classify_query_with_usage(
                query,
                strategy="hybrid",
                has_documents=True,
            )
        )
        assert res["route"] == expected
        assert res["routing_method"] == "rule"
        assert res["confidence"] == 1.0


def test_hybrid_router_has_documents_false_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intent_router.set_cached_knn_index(None, None)

    class MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": "debate"}}

    class MockClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> MockResp:
            return MockResp()

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    res = asyncio.run(
        intent_router.classify_query_with_usage(
            "What are the four specialized agents in IntelliDesk?",
            strategy="hybrid",
            has_documents=False,
        )
    )
    assert res["route"] == "debate"
    assert res["routing_method"] == "llm"
    assert "doc_aware_override" not in res


def test_chat_and_stream_include_routing_metadata(
    router_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": "Debate comparison."}}

    class MockClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> MockResp:
            return MockResp()

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    chat_resp = router_client.post(
        "/api/chat",
        json={"message": "Compare pros and cons of SQLite vs Postgres"},
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert chat_body["route"] == "debate"
    assert chat_body["routing_method"] == "rule"
    assert chat_body["confidence"] == 1.0

    stream_resp = router_client.post(
        "/api/chat/stream",
        json={"message": "Compare pros and cons of SQLite vs Postgres"},
    )
    assert stream_resp.status_code == 200
    done_line = [
        line for line in stream_resp.text.splitlines() if line.startswith("data: ")
    ][-1]
    done_payload = json.loads(done_line.removeprefix("data: "))
    assert done_payload["route"] == "debate"
    assert done_payload["routing_method"] == "rule"
    assert done_payload["confidence"] == 1.0


def test_production_router_config_matches_eval_config() -> None:
    prod_cfg = intent_router.get_production_router_config()
    assert prod_cfg["strategy"] == config.ROUTER_STRATEGY
    assert prod_cfg["knn_k"] == intent_router.HYBRID_KNN_K
    assert prod_cfg["top_sim_threshold"] == intent_router.HYBRID_TOP_SIM_THRESHOLD
    assert prod_cfg["margin_threshold"] == intent_router.HYBRID_MARGIN_THRESHOLD
    assert prod_cfg["train_source_hash"] == intent_router.router_train_sha256()
    assert len(prod_cfg["train_source_hash"]) == 64


def test_router_realistic_refuses_missing_or_empty_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_dir = tmp_path / "does_not_exist"
    monkeypatch.setattr(router_realistic, "ROUTER_REALISTIC_DIR", missing_dir)
    assert router_realistic.main([]) == 1

    empty_dir = tmp_path / "empty_realistic"
    empty_dir.mkdir()
    monkeypatch.setattr(router_realistic, "ROUTER_REALISTIC_DIR", empty_dir)
    assert router_realistic.main([]) == 1


def test_no_other_module_reads_router_realistic() -> None:
    """AST scan: only eval/router_realistic.py may reference router_realistic paths in code."""
    repo_root = Path(__file__).resolve().parent.parent
    violations: list[str] = []

    for folder in ("backend", "eval"):
        for py_file in sorted((repo_root / folder).rglob("*.py")):
            rel = py_file.relative_to(repo_root).as_posix()
            if rel == "eval/router_realistic.py":
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func_name = ""
                    if isinstance(node.func, ast.Name):
                        func_name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        func_name = node.func.attr
                    if func_name in {"Path", "open", "join", "glob", "rglob"}:
                        for arg in node.args:
                            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                                if "router_realistic" in arg.value:
                                    violations.append(f"{rel}:{node.lineno} ({func_name})")
                elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
                        if "router_realistic" in node.right.value:
                            violations.append(f"{rel}:{node.lineno} (path /)")

    assert violations == [], f"Unexpected router_realistic path references: {violations}"
