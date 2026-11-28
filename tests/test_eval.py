"""Tests for the IntelliDesk evaluation datasets, metrics, and offline runner."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pypdf import PdfReader

from backend.agents.router import VALID_ROUTES
from eval import metrics
from eval import run as eval_run
from eval.fixtures.generate_pdfs import SAMPLE_DOCUMENTS, generate_all_pdfs


def test_golden_dataset_has_30_questions_and_valid_source_pages(tmp_path: Path) -> None:
    pdf_paths = {p.name: p for p in generate_all_pdfs(tmp_path / "pdfs")}
    assert set(pdf_paths) == set(SAMPLE_DOCUMENTS)

    page_counts = {name: len(PdfReader(str(path)).pages) for name, path in pdf_paths.items()}
    items = json.loads(eval_run.GOLDEN_QA_PATH.read_text(encoding="utf-8"))

    assert len(items) == 30
    per_pdf: dict[str, int] = {}
    for item in items:
        pdf_name = item["pdf"]
        assert pdf_name in pdf_paths
        assert 1 <= item["source_page"] <= page_counts[pdf_name]
        assert item["question"].strip()
        assert item["expected_answer"].strip()
        per_pdf[pdf_name] = per_pdf.get(pdf_name, 0) + 1

    assert all(count == 10 for count in per_pdf.values())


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


def test_eval_run_skip_llm_writes_real_retrieval_results(tmp_path: Path) -> None:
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
    assert report["rag"]["num_questions"] == 30
    assert report["rag"]["hit_at_k"]["@5"]["page_hit_rate"] > 0.0
    assert report["rag"]["faithfulness"]["mean_score"] is None
    assert report["router"]["accuracy"] is None
    assert "N/A (skipped_ollama_unavailable)" in md_path.read_text(encoding="utf-8")


def test_eval_run_with_mocked_ollama_scores_router_and_faithfulness(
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

    class MockAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def get(self, url: str, **_: object) -> MockResponse:
            return MockResponse({"models": [{"name": "qwen3:8b"}, {"name": "judge:latest"}]})

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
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
            return MockResponse({"message": {"content": "Grounded answer from context."}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, json_path, md_path = asyncio.run(
        eval_run.run_eval(
            top_k=5,
            judge_model="judge:latest",
            results_dir=tmp_path / "results",
        )
    )

    assert json_path.exists() and md_path.exists()
    assert report["ollama_available"] is True
    assert report["rag"]["faithfulness"]["judge_model"] == "judge:latest"
    assert report["rag"]["faithfulness"]["mean_score"] == 1.0
    assert report["router"]["accuracy"] == 1.0
    assert report["router"]["confusion_matrix"]["pdf_qa"]["pdf_qa"] == 10
