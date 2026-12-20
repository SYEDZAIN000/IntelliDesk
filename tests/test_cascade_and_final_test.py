"""Tests for production cascade, provider think gating, timeout fallback, and final_test."""

import ast
import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.main import app
from backend.observability.metrics import metrics_registry
from backend.routers import upload as upload_router
from eval import final_test
from tests.test_api import _build_minimal_pdf


@pytest.fixture
def cascade_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    metrics_registry.reset()
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setattr(upload_router, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(chroma_dir))
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "hash")
    monkeypatch.setattr(config, "API_KEY", "")
    monkeypatch.setattr(config, "HOST", "127.0.0.1")
    monkeypatch.setattr(config, "ANSWER_STRATEGY", "cascade")
    monkeypatch.setenv("INTELLIDESK_SKIP_STARTUP_CHECKS", "1")
    with TestClient(app) as client:
        yield client


def _upload_sample_pdf(client: TestClient, text: str = "WidgetCache default TTL is 45s.") -> str:
    resp = client.post(
        "/api/upload",
        files={"file": ("spec.pdf", _build_minimal_pdf(text), "application/pdf")},
    )
    assert resp.status_code == 200
    return str(resp.json()["doc_id"])


def test_cascade_no_documents_returns_gated_without_llm_call(
    cascade_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []

    class FailIfCalledClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "FailIfCalledClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> object:
            calls.append((args, kwargs))
            raise AssertionError("LLM should not be called when no documents exist")

    monkeypatch.setattr(httpx, "AsyncClient", FailIfCalledClient)
    resp = cascade_client.post("/api/chat", json={"message": "Summarize the uploaded PDF."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer_stage"] == "gated"
    assert body["escalated"] is False
    assert body["sources"] == []
    assert calls == []


def test_cascade_stage1_non_refusal_does_not_escalate(
    cascade_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _upload_sample_pdf(cascade_client)
    seen_thinks: list[object] = []

    class MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "message": {"content": "The default TTL is 45s."},
                "prompt_eval_count": 20,
                "eval_count": 8,
            }

    class MockClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResp:
            seen_thinks.append(json.get("think"))
            return MockResp()

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    resp = cascade_client.post("/api/chat", json={"message": "Summarize the uploaded PDF."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["response"] == "The default TTL is 45s."
    assert body["answer_stage"] == "stage1"
    assert body["escalated"] is False
    assert len(body["sources"]) >= 1
    assert seen_thinks == [False]

    metrics = cascade_client.get("/api/metrics").json()
    assert metrics["cascade"]["stage1_answers"] == 1
    assert metrics["cascade"]["stage2_escalations"] == 0


def test_cascade_stage1_refusal_escalates_to_stage2_think_true(
    cascade_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _upload_sample_pdf(cascade_client)
    seen_thinks: list[object] = []

    class MockResp:
        def __init__(self, content: str) -> None:
            self._content = content

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "message": {"content": self._content},
                "prompt_eval_count": 15,
                "eval_count": 5,
            }

    class MockClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResp:
            think_val = json.get("think")
            seen_thinks.append(think_val)
            if think_val is True:
                return MockResp("Confirmed: default TTL is 45s.")
            return MockResp("not found")

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    resp = cascade_client.post("/api/chat", json={"message": "Summarize the uploaded PDF."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["response"] == "Confirmed: default TTL is 45s."
    assert body["answer_stage"] == "stage2"
    assert body["escalated"] is True
    assert seen_thinks == [False, True]

    metrics = cascade_client.get("/api/metrics").json()
    assert metrics["cascade"]["stage2_escalations"] == 1


def test_cascade_skips_stage2_when_provider_ignores_think(
    cascade_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _upload_sample_pdf(cascade_client)
    monkeypatch.setattr(config, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "sk-ant-test")
    call_count = 0

    class MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "content": [{"type": "text", "text": "not found"}],
                "usage": {"input_tokens": 10, "output_tokens": 2},
            }

    class MockClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> MockResp:
            nonlocal call_count
            call_count += 1
            return MockResp()

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    resp = cascade_client.post("/api/chat", json={"message": "Summarize the uploaded PDF."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["response"] == "not found"
    assert body["answer_stage"] == "stage1"
    assert body["escalated"] is False
    assert body["metadata"]["stage2_skipped_reason"] == "provider_does_not_support_think"
    assert call_count == 1


def test_cascade_stage2_timeout_returns_stage1_and_records_metrics(
    cascade_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _upload_sample_pdf(cascade_client)

    class MockResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"message": {"content": "not found"}, "prompt_eval_count": 10, "eval_count": 2}

    class MockClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResp:
            if json.get("think") is True:
                raise httpx.ReadTimeout("stage 2 timed out")
            return MockResp()

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    resp = cascade_client.post("/api/chat", json={"message": "Summarize the uploaded PDF."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["response"] == "not found"
    assert body["answer_stage"] == "stage1"
    assert body["escalated"] is False
    assert body["metadata"]["stage2_timeout"] is True

    metrics = cascade_client.get("/api/metrics").json()
    assert metrics["cascade"]["stage2_timeouts"] == 1


def test_final_test_manifest_log_and_isolated_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import asyncio

    from backend.rag.retriever import build_local_embedding_function

    final_dir = tmp_path / "final_test"
    pdf_dir = final_dir / "pdfs"
    pdf_dir.mkdir(parents=True)
    (pdf_dir / "heldout.pdf").write_bytes(
        _build_minimal_pdf("Heldout service listens on port 9443.")
    )
    questions_path = final_dir / "qa_final.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "id": "ft-1",
                    "question": "Which port does Heldout service listen on?",
                    "expected_answer": "9443",
                    "required_facts": ["9443"],
                }
            ]
        ),
        encoding="utf-8",
    )
    log_path = tmp_path / "results" / "final_test_runs.jsonl"
    results_dir = tmp_path / "results"

    async def fake_generate(*args: object, **kwargs: object) -> dict[str, object]:
        return {"answer": "9443", "latency_ms": 5.0}

    async def fake_judge(*args: object, **kwargs: object) -> dict[str, object]:
        return {"verdict": "correct", "reason": "ok"}

    monkeypatch.setattr(final_test, "generate_grounded_answer", fake_generate)
    monkeypatch.setattr(final_test, "judge_reference_based", fake_judge)

    embed_fn = build_local_embedding_function()
    report1 = asyncio.run(
        final_test.run_final_test(
            final_dir=final_dir,
            pdf_dir=pdf_dir,
            questions_path=questions_path,
            log_path=log_path,
            results_dir=results_dir,
            embedding_function=embed_fn,
        )
    )
    out1 = capsys.readouterr().out
    assert "run #1" in out1
    assert report1["run_number"] == 1
    assert report1["summary"]["accuracy"] == 1.0
    assert len(report1["manifest_files"]) == 2
    assert report1["manifest_hash"]

    # Second run increments run_number to 2
    report2 = asyncio.run(
        final_test.run_final_test(
            final_dir=final_dir,
            pdf_dir=pdf_dir,
            questions_path=questions_path,
            log_path=log_path,
            results_dir=results_dir,
            embedding_function=embed_fn,
        )
    )
    out2 = capsys.readouterr().out
    assert "run #2" in out2
    assert report2["run_number"] == 2

    log_records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in log_records] == ["started", "completed", "started", "completed"]
    assert log_records[0]["manifest_hash"] == report1["manifest_hash"]


def test_no_other_module_reads_final_test() -> None:
    """AST scan: only eval/final_test.py may reference final_test paths in code."""
    repo_root = Path(__file__).resolve().parent.parent
    violations: list[str] = []

    for folder in ("backend", "eval"):
        for py_file in sorted((repo_root / folder).rglob("*.py")):
            rel = py_file.relative_to(repo_root).as_posix()
            if rel == "eval/final_test.py":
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
                                if "final_test" in arg.value:
                                    violations.append(f"{rel}:{node.lineno} ({func_name})")
                elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    if isinstance(node.right, ast.Constant) and isinstance(node.right.value, str):
                        if "final_test" in node.right.value:
                            violations.append(f"{rel}:{node.lineno} (path /)")

    assert violations == [], f"Unexpected final_test path references: {violations}"
