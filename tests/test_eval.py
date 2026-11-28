"""Tests for the IntelliDesk evaluation datasets, metrics, embedders, and runner."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pypdf import PdfReader

from backend.agents.router import VALID_ROUTES
from backend.rag.retriever import get_embedding_function
from eval import metrics
from eval import run as eval_run
from eval.fixtures.generate_pdfs import DISTRACTOR_PDFS, SAMPLE_DOCUMENTS, generate_all_pdfs


def test_golden_dataset_has_70_easy_and_hard_questions_and_5_pdfs(tmp_path: Path) -> None:
    pdf_paths = {p.name: p for p in generate_all_pdfs(tmp_path / "pdfs")}
    assert set(pdf_paths) == set(SAMPLE_DOCUMENTS)
    assert len(pdf_paths) == 5

    page_counts = {name: len(PdfReader(str(path)).pages) for name, path in pdf_paths.items()}
    items = json.loads(eval_run.GOLDEN_QA_PATH.read_text(encoding="utf-8"))

    assert len(items) == 70
    ids = [item["id"] for item in items]
    assert len(set(ids)) == 70

    difficulty_counts = {"easy": 0, "hard": 0}
    per_pdf: dict[str, int] = {}
    for item in items:
        pdf_name = item["pdf"]
        difficulty = item["difficulty"]
        assert pdf_name in pdf_paths
        assert pdf_name not in DISTRACTOR_PDFS
        assert difficulty in difficulty_counts
        assert 1 <= item["source_page"] <= page_counts[pdf_name]
        assert item["question"].strip()
        assert item["expected_answer"].strip()
        difficulty_counts[difficulty] += 1
        per_pdf[pdf_name] = per_pdf.get(pdf_name, 0) + 1

    assert difficulty_counts == {"easy": 30, "hard": 40}
    assert set(per_pdf) == set(SAMPLE_DOCUMENTS) - set(DISTRACTOR_PDFS)


def test_router_dataset_has_40_balanced_queries() -> None:
    items = json.loads(eval_run.ROUTER_QUERIES_PATH.read_text(encoding="utf-8"))
    assert len(items) == 40

    counts = {route: 0 for route in VALID_ROUTES}
    for item in items:
        assert item["expected_route"] in VALID_ROUTES
        assert item["query"].strip()
        counts[item["expected_route"]] += 1

    assert all(count == 10 for count in counts.values())


def test_metrics_percentiles_hit_at_k_and_confusion_matrix() -> None:
    assert metrics.percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    p95 = metrics.percentile([float(x) for x in range(1, 101)], 95)
    assert p95 is not None and 95.0 <= p95 <= 96.0

    chunks = [
        {"metadata": {"source": "a.pdf", "page": 2}},
        {"metadata": {"source": "b.pdf", "page": 1}},
    ]
    assert metrics.compute_hit_at_k(chunks, "a.pdf", 1, k=1) == (True, False)
    assert metrics.compute_hit_at_k(chunks, "b.pdf", 1, k=2) == (True, True)

    summary = metrics.summarize_retrieval_hits(
        [
            {
                "retrieval_ms": 10.0,
                "hits": {"@1": {"doc": True, "page": False}, "@5": {"doc": True, "page": True}},
            },
            {
                "retrieval_ms": 20.0,
                "hits": {"@1": {"doc": False, "page": False}, "@5": {"doc": True, "page": False}},
            },
        ],
        ks=(1, 5),
    )
    assert summary["num_questions"] == 2
    assert summary["hit_at_k"]["@1"]["doc_hit_rate"] == 0.5
    assert summary["hit_at_k"]["@5"]["page_hit_rate"] == 0.5

    matrix = metrics.build_confusion_matrix(
        [
            {"expected_route": "pdf_qa", "predicted_route": "pdf_qa"},
            {"expected_route": "pdf_qa", "predicted_route": "debate"},
            {"expected_route": "code_review", "predicted_route": "code_review"},
        ],
        VALID_ROUTES,
    )
    assert matrix["pdf_qa"]["pdf_qa"] == 1
    assert matrix["pdf_qa"]["debate"] == 1
    assert matrix["code_review"]["code_review"] == 1


def test_get_embedding_function_selects_hash_and_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hash_fn = get_embedding_function("hash")
    assert hash_fn.name() == "intellidesk_local_hash"
    hash_vecs = hash_fn(["hello world"])
    assert len(hash_vecs) == 1 and len(hash_vecs[0]) == 256

    seen_payloads: list[dict[str, object]] = []

    class MockResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return self._payload

    class MockClient:
        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> "MockClient":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            seen_payloads.append({"url": url, "json": json})
            inputs = json["input"]
            assert isinstance(inputs, list)
            return MockResponse({"embeddings": [[0.1, 0.2, 0.3] for _ in inputs]})

    monkeypatch.setattr(httpx, "Client", MockClient)
    ollama_fn = get_embedding_function(
        "ollama",
        ollama_url="http://localhost:11434/",
        embed_model="nomic-embed-text",
    )
    assert ollama_fn.name() == "intellidesk_ollama_embed"
    vecs = ollama_fn(["alpha", "beta"])
    assert len(vecs) == 2
    assert seen_payloads[0]["url"] == "http://localhost:11434/api/embed"
    assert seen_payloads[0]["json"] == {"model": "nomic-embed-text", "input": ["alpha", "beta"]}

    with pytest.raises(ValueError, match="Unsupported embedding backend"):
        get_embedding_function("unknown-backend")


def test_eval_run_skip_llm_marks_ollama_embedder_and_llm_skipped(tmp_path: Path) -> None:
    report, json_path, md_path = asyncio.run(
        eval_run.run_eval(
            top_k=5,
            skip_llm=True,
            results_dir=tmp_path / "results",
        )
    )

    assert json_path.exists()
    assert md_path.exists()
    assert report["ollama_available"] is False
    assert report["rag"]["num_pdfs"] == 5
    assert report["rag"]["num_questions"] == 70

    hash_rep = report["rag"]["embedders"]["hash"]
    assert hash_rep["status"] == "completed"
    assert hash_rep["splits"]["easy"]["num_questions"] == 30
    assert hash_rep["splits"]["hard"]["num_questions"] == 40
    assert hash_rep["splits"]["easy"]["hit_at_k"]["@5"]["page_hit_rate"] > 0.0

    ollama_rep = report["rag"]["embedders"]["ollama"]
    assert ollama_rep["status"] == "skipped_ollama_unavailable"
    assert ollama_rep["hit_at_k"] is None
    assert ollama_rep["splits"]["easy"]["hit_at_k"] is None
    assert ollama_rep["splits"]["hard"]["hit_at_k"] is None

    assert report["rag"]["faithfulness"]["mean_score"] is None
    assert report["router"]["accuracy"] is None

    md_text = md_path.read_text(encoding="utf-8")
    assert "## RAG Retrieval Comparison (Easy vs Hard)" in md_text
    assert "| `hash` | `intellidesk_local_hash` | `easy` | 30 |" in md_text
    assert "| `hash` | `intellidesk_local_hash` | `hard` | 40 |" in md_text
    assert (
        "| `ollama` | `nomic-embed-text` | `easy` | 30 | N/A (skipped_ollama_unavailable)"
        in md_text
    )
    assert (
        "| `ollama` | `nomic-embed-text` | `hard` | 40 | N/A (skipped_ollama_unavailable)"
        in md_text
    )


def _fake_embed_vector(text: str) -> list[float]:
    lowered = text.lower()
    return [
        float(sum(ord(ch) for ch in lowered[:40]) % 97 + 1),
        float(len(lowered) % 53 + 1),
        float(lowered.count("a") + lowered.count("e") + 1),
        float(lowered.count("i") + lowered.count("o") + 1),
    ]


def test_eval_run_with_mocked_ollama_runs_both_embedders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router_items = json.loads(eval_run.ROUTER_QUERIES_PATH.read_text(encoding="utf-8"))
    route_lookup = {item["query"]: item["expected_route"] for item in router_items}

    class MockResponse:
        def __init__(self, payload: dict[str, object], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return self._payload

    class MockSyncClient:
        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> "MockSyncClient":
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            inputs = json["input"]
            assert isinstance(inputs, list)
            return MockResponse({"embeddings": [_fake_embed_vector(str(t)) for t in inputs]})

    class MockAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def get(self, url: str, **_: object) -> MockResponse:
            return MockResponse(
                {
                    "models": [
                        {"name": "qwen3:8b"},
                        {"name": "judge:latest"},
                        {"name": "nomic-embed-text:latest"},
                    ]
                }
            )

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if url.endswith("/api/embed"):
                return MockResponse({})
            messages = json["messages"]
            assert isinstance(messages, list)
            system_msg = messages[0]["content"]
            user_msg = messages[1]["content"]

            if "intent classifier" in system_msg:
                assert json.get("think") is False
                inner = user_msg.split("<user_query>\n", 1)[1].rsplit("\n</user_query>", 1)[0]
                return MockResponse({"message": {"content": route_lookup[inner]}})
            if "faithfulness judge" in system_msg:
                assert json.get("think") is False
                return MockResponse(
                    {"message": {"content": '{"score": 1.0, "reason": "Supported."}'}}
                )
            return MockResponse({"message": {"content": "Grounded answer from context."}})

    monkeypatch.setattr(httpx, "Client", MockSyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, json_path, md_path = asyncio.run(
        eval_run.run_eval(
            top_k=5,
            results_dir=tmp_path / "results",
        )
    )

    assert json_path.exists() and md_path.exists()
    assert report["ollama_available"] is True
    assert report["rag"]["embedders"]["hash"]["status"] == "completed"
    assert report["rag"]["embedders"]["ollama"]["status"] == "completed"
    assert report["rag"]["embedders"]["ollama"]["splits"]["easy"]["num_questions"] == 30
    assert report["rag"]["embedders"]["ollama"]["splits"]["hard"]["num_questions"] == 40
    assert report["rag"]["faithfulness"]["judge_model"] == "qwen3:4b"
    assert report["rag"]["faithfulness"]["answer_model"] == "qwen3:4b"
    assert report["rag"]["faithfulness"]["sample_size"] == 20
    assert report["rag"]["faithfulness"]["easy_samples"] == 10
    assert report["rag"]["faithfulness"]["hard_samples"] == 10
    assert report["rag"]["faithfulness"]["mean_score"] == 1.0
    assert report["router"]["model"] == "qwen3:1.7b"
    assert report["router"]["accuracy"] == 1.0
    assert report["router"]["confusion_matrix"]["pdf_qa"]["pdf_qa"] == 10

    md_text = md_path.read_text(encoding="utf-8")
    assert "| `ollama` | `nomic-embed-text` | `easy` | 30 |" in md_text
    assert "| `ollama` | `nomic-embed-text` | `hard` | 40 |" in md_text
    assert "skipped_ollama_unavailable" not in md_text


def test_eval_run_skips_ollama_embedder_when_model_not_pulled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router_items = json.loads(eval_run.ROUTER_QUERIES_PATH.read_text(encoding="utf-8"))
    route_lookup = {item["query"]: item["expected_route"] for item in router_items}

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

        async def get(self, url: str, **_: object) -> MockResponse:
            return MockResponse({"models": [{"name": "qwen3:8b"}]})

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if url.endswith("/api/embed"):
                return MockResponse({})
            messages = json["messages"]
            assert isinstance(messages, list)
            system_msg = messages[0]["content"]
            user_msg = messages[1]["content"]
            if "intent classifier" in system_msg:
                inner = user_msg.split("<user_query>\n", 1)[1].rsplit("\n</user_query>", 1)[0]
                return MockResponse({"message": {"content": route_lookup[inner]}})
            if "faithfulness judge" in system_msg:
                return MockResponse(
                    {"message": {"content": '{"score": 1.0, "reason": "Supported."}'}}
                )
            return MockResponse({"message": {"content": "Grounded answer."}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, _, md_path = asyncio.run(
        eval_run.run_eval(top_k=5, results_dir=tmp_path / "results")
    )

    assert report["ollama_available"] is True
    assert report["rag"]["embedders"]["hash"]["status"] == "completed"
    assert report["rag"]["embedders"]["ollama"]["status"] == "skipped_embed_model_unavailable"
    assert report["rag"]["faithfulness"]["mean_score"] == 1.0
    assert report["router"]["accuracy"] == 1.0
    assert "N/A (skipped_embed_model_unavailable)" in md_path.read_text(encoding="utf-8")


def test_sample_balanced_questions_and_judge_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = json.loads(eval_run.GOLDEN_QA_PATH.read_text(encoding="utf-8"))
    sampled = metrics.sample_balanced_questions(items, 20)
    assert len(sampled) == 20
    assert sum(1 for item in sampled if item["difficulty"] == "easy") == 10
    assert sum(1 for item in sampled if item["difficulty"] == "hard") == 10

    seen_judge_models: list[str] = []
    seen_judge_thinks: list[object] = []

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

        async def get(self, url: str, **_: object) -> MockResponse:
            return MockResponse({"models": [{"name": "qwen3:4b"}, {"name": "custom-judge:latest"}]})

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if url.endswith("/api/embed"):
                return MockResponse({})
            messages = json["messages"]
            assert isinstance(messages, list)
            system_msg = messages[0]["content"]
            if "intent classifier" in system_msg:
                return MockResponse({"message": {"content": "pdf_qa"}})
            if "faithfulness judge" in system_msg:
                seen_judge_models.append(str(json["model"]))
                seen_judge_thinks.append(json.get("think"))
                return MockResponse(
                    {"message": {"content": '{"score": 0.9, "reason": "Mostly supported."}'}}
                )
            return MockResponse({"message": {"content": "Answer."}})

    monkeypatch.setenv("EVAL_JUDGE_MODEL", "custom-judge:latest")
    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, _, _ = asyncio.run(
        eval_run.run_eval(
            top_k=5,
            faithfulness_samples=6,
            results_dir=tmp_path / "results",
        )
    )
    assert report["rag"]["faithfulness"]["judge_model"] == "custom-judge:latest"
    assert report["rag"]["faithfulness"]["sample_size"] == 6
    assert report["rag"]["faithfulness"]["easy_samples"] == 3
    assert report["rag"]["faithfulness"]["hard_samples"] == 3
    assert seen_judge_models == ["custom-judge:latest"] * 6
    assert seen_judge_thinks == [False] * 6


def test_eval_run_handles_ollama_oom_error_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router_items = json.loads(eval_run.ROUTER_QUERIES_PATH.read_text(encoding="utf-8"))
    route_lookup = {item["query"]: item["expected_route"] for item in router_items}

    class MockResponse:
        def __init__(self, payload: dict[str, object], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                req = httpx.Request("POST", "http://localhost:11434/api/chat")
                resp = httpx.Response(self.status_code, request=req)
                raise httpx.HTTPStatusError("Server error", request=req, response=resp)

        def json(self) -> dict[str, object]:
            return self._payload

    class MockAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def get(self, url: str, **_: object) -> MockResponse:
            return MockResponse({"models": [{"name": "qwen3:4b"}, {"name": "qwen3:1.7b"}]})

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if json["model"] == "qwen3:4b":
                return MockResponse({"error": "out of memory"}, status_code=500)
            messages = json["messages"]
            assert isinstance(messages, list)
            user_msg = messages[1]["content"]
            inner = user_msg.split("<user_query>\n", 1)[1].rsplit("\n</user_query>", 1)[0]
            return MockResponse({"message": {"content": route_lookup[inner]}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, json_path, md_path = asyncio.run(
        eval_run.run_eval(top_k=5, results_dir=tmp_path / "results")
    )
    assert json_path.exists() and md_path.exists()
    assert report["rag"]["faithfulness"]["status"] == "failed_ollama_error"
    assert report["rag"]["faithfulness"]["mean_score"] is None
    assert report["router"]["status"] == "completed"
    assert report["router"]["accuracy"] == 1.0
