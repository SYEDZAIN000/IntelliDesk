"""Tests for the IntelliDesk evaluation datasets, metrics, routers, and runner."""

import asyncio
import json
import math
from pathlib import Path

import httpx
import pytest
from pypdf import PdfReader

from backend import config
from backend.agents.router import (
    VALID_ROUTES,
    VALID_STRATEGIES,
    EmbeddingRouterIndex,
    classify_by_rules,
    classify_query_with_usage,
    load_router_train_examples,
)
from backend.rag.retriever import get_embedding_function
from eval import generate_human_labels_template as labels_gen
from eval import metrics
from eval import run as eval_run
from eval.fixtures.generate_pdfs import DISTRACTOR_PDFS, SAMPLE_DOCUMENTS, generate_all_pdfs


def test_golden_dataset_has_80_questions_required_facts_and_10_unanswerable(tmp_path: Path) -> None:
    pdf_paths = {p.name: p for p in generate_all_pdfs(tmp_path / "pdfs")}
    assert set(pdf_paths) == set(SAMPLE_DOCUMENTS)
    assert len(pdf_paths) == 5

    page_counts = {name: len(PdfReader(str(path)).pages) for name, path in pdf_paths.items()}
    items = json.loads(eval_run.GOLDEN_QA_PATH.read_text(encoding="utf-8"))

    assert len(items) == 80
    ids = [item["id"] for item in items]
    assert len(set(ids)) == 80

    difficulty_counts = {"easy": 0, "hard": 0, "unanswerable": 0}
    per_pdf: dict[str, int] = {}
    for item in items:
        difficulty = item["difficulty"]
        assert difficulty in difficulty_counts
        assert item["question"].strip()
        assert item["expected_answer"].strip()
        difficulty_counts[difficulty] += 1

        required_facts = item.get("required_facts")
        assert isinstance(required_facts, list)
        if difficulty == "unanswerable":
            assert item["pdf"] is None
            assert item["source_page"] is None
            assert required_facts == []
        else:
            pdf_name = item["pdf"]
            assert pdf_name in pdf_paths
            assert pdf_name not in DISTRACTOR_PDFS
            assert 1 <= item["source_page"] <= page_counts[pdf_name]
            assert 1 <= len(required_facts) <= 3
            for fact in required_facts:
                if isinstance(fact, str):
                    assert fact.strip()
                else:
                    assert isinstance(fact, list) and len(fact) >= 2
                    assert all(isinstance(alias, str) and alias.strip() for alias in fact)
            per_pdf[pdf_name] = per_pdf.get(pdf_name, 0) + 1

    assert difficulty_counts == {"easy": 30, "hard": 40, "unanswerable": 10}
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


def test_router_train_dataset_has_60_balanced_queries_and_no_exact_overlap() -> None:
    train_items = load_router_train_examples(eval_run.ROUTER_TRAIN_PATH)
    test_items = json.loads(eval_run.ROUTER_QUERIES_PATH.read_text(encoding="utf-8"))

    assert len(train_items) == 100
    assert len({item["id"] for item in train_items}) == 100

    counts = {route: 0 for route in VALID_ROUTES}
    train_queries: set[str] = set()
    for item in train_items:
        assert item["expected_route"] in VALID_ROUTES
        norm = " ".join(item["query"].strip().lower().split())
        assert norm
        assert norm not in train_queries
        train_queries.add(norm)
        counts[item["expected_route"]] += 1

    assert all(count >= 15 for count in counts.values())

    test_queries = {" ".join(item["query"].strip().lower().split()) for item in test_items}
    assert train_queries.isdisjoint(test_queries)


def test_router_train_nomic_embedding_leakage() -> None:
    """Fail if any train/test query pair has nomic-embed-text cosine similarity > 0.9."""
    try:
        tags_resp = httpx.get("http://127.0.0.1:11434/api/tags", timeout=2.0)
        tags_resp.raise_for_status()
        models = [m.get("name", "") for m in tags_resp.json().get("models", [])]
    except (httpx.HTTPError, ValueError):
        pytest.skip("Ollama unreachable; skipping live nomic-embed-text leakage check.")

    if not eval_run.is_ollama_model_available("nomic-embed-text", models):
        pytest.skip("nomic-embed-text not pulled; skipping live leakage check.")

    train_items = load_router_train_examples(eval_run.ROUTER_TRAIN_PATH)
    test_items = json.loads(eval_run.ROUTER_QUERIES_PATH.read_text(encoding="utf-8"))

    with httpx.Client(timeout=120) as client:
        tr_resp = client.post(
            "http://127.0.0.1:11434/api/embed",
            json={"model": "nomic-embed-text", "input": [x["query"] for x in train_items]},
        )
        tr_resp.raise_for_status()
        te_resp = client.post(
            "http://127.0.0.1:11434/api/embed",
            json={"model": "nomic-embed-text", "input": [x["query"] for x in test_items]},
        )
        te_resp.raise_for_status()

    def _norm(vec: list[float]) -> list[float]:
        mag = math.sqrt(sum(v * v for v in vec))
        return [v / mag for v in vec] if mag > 0 else vec

    tr_vecs = [_norm(v) for v in tr_resp.json()["embeddings"]]
    te_vecs = [_norm(v) for v in te_resp.json()["embeddings"]]

    max_sim = -1.0
    max_pair = ("", "")
    for tr_item, tr_vec in zip(train_items, tr_vecs, strict=True):
        for te_item, te_vec in zip(test_items, te_vecs, strict=True):
            sim = sum(a * b for a, b in zip(tr_vec, te_vec, strict=True))
            if sim > max_sim:
                max_sim = sim
                max_pair = (tr_item["id"], te_item["id"])

    print(f"Max nomic-embed-text train/test cosine similarity: {max_sim:.4f} ({max_pair})")
    assert max_sim <= 0.9, f"Leakage detected: {max_pair} cosine similarity {max_sim:.4f} > 0.9"


def test_metrics_percentiles_wilson_hit_at_k_and_confusion_matrix() -> None:
    assert metrics.percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    p95 = metrics.percentile([float(x) for x in range(1, 101)], 95)
    assert p95 is not None and 95.0 <= p95 <= 96.0

    low, high = metrics.wilson_interval(23, 40)
    assert 0.40 <= low < 0.575 < high <= 0.75
    assert metrics.wilson_interval(0, 0) == (0.0, 0.0)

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
    assert summary["hit_at_k"]["@1"]["doc_hit_ci95"] == [0.0945, 0.9055]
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


def test_deterministic_fact_match_checks_expected_facts_present_and_missing() -> None:
    expected = "Q3 ARR reached 4.82 million USD across 142 enterprise accounts."
    present_res = metrics.compute_deterministic_fact_match(
        "In Q3, ARR was 4.82 million USD across 142 enterprise accounts.",
        expected,
    )
    assert present_res["fact_match_score"] == 1.0
    assert present_res["all_facts_present"] is True
    assert present_res["missing_facts"] == []

    partial_res = metrics.compute_deterministic_fact_match(
        "Revenue reached 4.82 million USD in Q3.",
        expected,
    )
    assert 0.0 < partial_res["fact_match_score"] < 1.0
    assert partial_res["all_facts_present"] is False
    assert "142" in partial_res["missing_facts"]

    missing_res = metrics.compute_deterministic_fact_match(
        "The provided documents do not mention this figure.",
        expected,
    )
    assert missing_res["fact_match_score"] == 0.0
    assert missing_res["all_facts_present"] is False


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


def test_router_strategies_few_shot_knn_and_hybrid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert classify_by_rules("Analyze orders.csv for outliers") == "data_analysis"
    assert classify_by_rules("Check ```python\nx=1\n```") == "code_review"
    assert classify_by_rules("Weigh pros and cons of Redis vs Memcached") == "debate"
    assert classify_by_rules("Summarize page 2 of report.pdf") == "pdf_qa"
    assert classify_by_rules("Compare report.pdf and script.py pros and cons") is None

    train_items = [
        {"id": "t1", "expected_route": "pdf_qa", "query": "handbook citation query"},
        {"id": "t2", "expected_route": "code_review", "query": "concurrency lock bug"},
        {"id": "t3", "expected_route": "data_analysis", "query": "quarterly metric variance"},
        {"id": "t4", "expected_route": "debate", "query": "architecture trade analysis"},
    ]

    def _route_vec(text: str) -> list[float]:
        lowered = text.lower()
        if "handbook" in lowered or "citation" in lowered:
            return [1.0, 0.0, 0.0, 0.0]
        if "concurrency" in lowered or "lock" in lowered:
            return [0.0, 1.0, 0.0, 0.0]
        if "metric" in lowered or "variance" in lowered:
            return [0.0, 0.0, 1.0, 0.0]
        if "trade" in lowered or "architecture" in lowered:
            return [0.0, 0.0, 0.0, 1.0]
        return [0.25, 0.25, 0.25, 0.25]

    seen_chat_bodies: list[dict[str, object]] = []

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
            if url.endswith("/api/embed"):
                inputs = json["input"]
                assert isinstance(inputs, list)
                return MockResponse({"embeddings": [_route_vec(str(t)) for t in inputs]})
            seen_chat_bodies.append(json)
            return MockResponse({"message": {"content": "debate"}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    few_shot_res = asyncio.run(
        classify_query_with_usage(
            "Check concurrency lock",
            strategy="few_shot",
            train_items=train_items,
            base_url="http://127.0.0.1:11434",
        )
    )
    assert few_shot_res["decision_source"] == "few_shot"
    assert seen_chat_bodies[-1]["think"] is False
    assert len(seen_chat_bodies[-1]["messages"]) > 2  # system + few-shot turns + target

    index = asyncio.run(
        EmbeddingRouterIndex.build(
            base_url="http://127.0.0.1:11434",
            embed_model="nomic-embed-text",
            train_items=train_items,
        )
    )
    knn_res = asyncio.run(
        classify_query_with_usage(
            "quarterly variance breakdown",
            strategy="embedding_knn",
            knn_index=index,
            knn_k=3,
            base_url="http://127.0.0.1:11434",
        )
    )
    assert knn_res["route"] == "data_analysis"
    assert knn_res["decision_source"] == "knn"

    # Hybrid: rule path makes zero network calls
    rule_res = asyncio.run(
        classify_query_with_usage(
            "Inspect sales_q3.csv columns",
            strategy="hybrid",
            knn_index=index,
            base_url="http://127.0.0.1:11434",
        )
    )
    assert rule_res["route"] == "data_analysis"
    assert rule_res["decision_source"] == "rule"

    # Hybrid: confident kNN path
    knn_hybrid_res = asyncio.run(
        classify_query_with_usage(
            "concurrency bug",
            strategy="hybrid",
            knn_index=index,
            knn_k=3,
            hybrid_top_sim=0.55,
            hybrid_margin=0.20,
            base_url="http://127.0.0.1:11434",
        )
    )
    assert knn_hybrid_res["route"] == "code_review"
    assert knn_hybrid_res["decision_source"] == "knn"

    # Hybrid: low-confidence kNN falls back to few-shot LLM
    calls_before = len(seen_chat_bodies)
    llm_hybrid_res = asyncio.run(
        classify_query_with_usage(
            "ambiguous unclassified prompt",
            strategy="hybrid",
            train_items=train_items,
            knn_index=index,
            knn_k=3,
            hybrid_top_sim=0.90,
            hybrid_margin=0.50,
            base_url="http://127.0.0.1:11434",
        )
    )
    assert llm_hybrid_res["route"] == "debate"
    assert llm_hybrid_res["decision_source"] == "llm_fallback"
    assert len(seen_chat_bodies) == calls_before + 1


def test_eval_run_skip_llm_marks_ollama_embedder_and_routers_skipped(tmp_path: Path) -> None:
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

    for strat in VALID_STRATEGIES:
        assert report["routers"][strat]["status"] == "skipped_ollama_unavailable"
        assert report["routers"][strat]["accuracy"] is None

    md_text = md_path.read_text(encoding="utf-8")
    assert "## RAG Retrieval Comparison (Easy vs Hard)" in md_text
    assert "## Router Comparison (Held-Out 40 Queries)" in md_text
    assert "| `hash` | `intellidesk_local_hash` | `easy` | 30 |" in md_text
    assert (
        "| `ollama` | `nomic-embed-text` | `easy` | 30 | N/A (skipped_ollama_unavailable)"
        in md_text
    )
    for strat in VALID_STRATEGIES:
        assert f"| `{strat}` | N/A (skipped_ollama_unavailable)" in md_text


def _fake_embed_vector(text: str) -> list[float]:
    lowered = text.lower()
    return [
        float(sum(ord(ch) for ch in lowered[:40]) % 97 + 1),
        float(len(lowered) % 53 + 1),
        float(lowered.count("a") + lowered.count("e") + 1),
        float(lowered.count("i") + lowered.count("o") + 1),
    ]


def test_eval_run_with_mocked_ollama_runs_both_embedders_and_four_routers(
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
                        {"name": "qwen3:1.7b"},
                        {"name": "nomic-embed-text:latest"},
                    ]
                }
            )

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if url.endswith("/api/embed"):
                inputs = json["input"]
                assert isinstance(inputs, list)
                return MockResponse({"embeddings": [_fake_embed_vector(str(t)) for t in inputs]})
            messages = json["messages"]
            assert isinstance(messages, list)
            if not messages:
                return MockResponse({"message": {"content": ""}})
            system_msg = messages[0]["content"]
            user_msg = messages[-1]["content"]

            if "intent classifier" in system_msg:
                assert json.get("think") is False
                inner = user_msg.split("<user_query>\n", 1)[1].rsplit("\n</user_query>", 1)[0]
                return MockResponse({"message": {"content": route_lookup.get(inner, "pdf_qa")}})
            if "evaluation judge" in system_msg:
                assert json.get("think") is False
                return MockResponse(
                    {"message": {"content": '{"verdict": "correct", "reason": "Matches."}'}}
                )
            return MockResponse({"message": {"content": "127.0.0.1 8000 1000 200 5 11434 20 50 5"}})

    monkeypatch.setattr(httpx, "Client", MockSyncClient)
    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, json_path, md_path = asyncio.run(
        eval_run.run_eval(
            top_k=5,
            cold_swap_samples=2,
            results_dir=tmp_path / "results",
        )
    )

    assert json_path.exists() and md_path.exists()
    assert report["ollama_available"] is True
    assert report["rag"]["embedders"]["hash"]["status"] == "completed"
    assert report["rag"]["embedders"]["ollama"]["status"] == "completed"
    assert report["rag"]["faithfulness"]["judge_model"] == "qwen3:1.7b"
    assert report["rag"]["faithfulness"]["answer_model"] == "qwen3:1.7b"
    assert report["rag"]["faithfulness"]["sample_size"] == 20
    assert report["rag"]["faithfulness"]["headline_accuracy"] == 1.0
    assert report["rag"]["faithfulness"]["non_refusal_accuracy"] == 1.0
    assert report["rag"]["faithfulness"]["mean_score"] == 1.0
    assert report["rag"]["faithfulness"]["mean_fact_match"] is not None
    assert report["rag"]["faithfulness"]["legacy_fact_recall"] is not None
    assert report["rag"]["faithfulness"]["fact_pass_rate"] is not None
    assert report["rag"]["unanswerable"]["total_unanswerable"] == 10
    assert report["rag"]["unanswerable"]["completed_samples"] == 10

    assert set(report["routers"]) == set(VALID_STRATEGIES)
    for strat in VALID_STRATEGIES:
        r_rep = report["routers"][strat]
        assert r_rep["status"] == "completed"
        assert r_rep["accuracy_ci95"] is not None
        assert r_rep["warm_latency_ms"]["n"] == 40
        assert r_rep["cold_swap_latency_ms"]["n"] == 2
    assert report["routers"]["baseline"]["accuracy"] == 1.0
    assert report["routers"]["few_shot"]["accuracy"] == 1.0
    assert report["routers"]["hybrid"]["cold_swap_latency_ms"]["p95"] is None

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Router Comparison (Held-Out 40 Queries)" in md_text
    assert "## Unanswerable Question Abstention Summary (Separate from Answerable)" in md_text
    assert "Curated Fact Recall" in md_text
    assert "Legacy Fact Recall" in md_text
    assert "includes model load/unload; not representative of a warm service" in md_text
    assert "median " in md_text
    for strat in VALID_STRATEGIES:
        assert f"| `{strat}` |" in md_text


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
            return MockResponse({"models": [{"name": "qwen3:1.7b"}]})

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if url.endswith("/api/embed"):
                return MockResponse({})
            messages = json["messages"]
            assert isinstance(messages, list)
            if not messages:
                return MockResponse({"message": {"content": ""}})
            system_msg = messages[0]["content"]
            user_msg = messages[-1]["content"]
            if "intent classifier" in system_msg:
                inner = user_msg.split("<user_query>\n", 1)[1].rsplit("\n</user_query>", 1)[0]
                return MockResponse({"message": {"content": route_lookup.get(inner, "pdf_qa")}})
            if "evaluation judge" in system_msg:
                return MockResponse(
                    {"message": {"content": '{"verdict": "correct", "reason": "Matches."}'}}
                )
            return MockResponse({"message": {"content": "Grounded answer."}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, _, md_path = asyncio.run(
        eval_run.run_eval(top_k=5, cold_swap_samples=2, results_dir=tmp_path / "results")
    )

    assert report["ollama_available"] is True
    assert report["rag"]["embedders"]["hash"]["status"] == "completed"
    assert report["rag"]["embedders"]["ollama"]["status"] == "skipped_embed_model_unavailable"
    assert report["routers"]["embedding_knn"]["status"] == "skipped_embed_model_unavailable"
    assert report["routers"]["baseline"]["accuracy"] == 1.0
    assert "N/A (skipped_embed_model_unavailable)" in md_path.read_text(encoding="utf-8")


def test_sample_balanced_questions_and_judge_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = json.loads(eval_run.GOLDEN_QA_PATH.read_text(encoding="utf-8"))
    answerable = [item for item in items if item["difficulty"] != "unanswerable"]
    sampled = metrics.sample_balanced_questions(answerable, 20)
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
            return MockResponse(
                {"models": [{"name": "qwen3:1.7b"}, {"name": "custom-judge:latest"}]}
            )

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if url.endswith("/api/embed"):
                return MockResponse({})
            messages = json["messages"]
            assert isinstance(messages, list)
            if not messages:
                return MockResponse({"message": {"content": ""}})
            system_msg = messages[0]["content"]
            if "intent classifier" in system_msg:
                return MockResponse({"message": {"content": "pdf_qa"}})
            if "evaluation judge" in system_msg:
                seen_judge_models.append(str(json["model"]))
                seen_judge_thinks.append(json.get("think"))
                return MockResponse(
                    {"message": {"content": '{"verdict": "correct", "reason": "Verified."}'}}
                )
            return MockResponse({"message": {"content": "Answer."}})

    monkeypatch.setenv("EVAL_JUDGE_MODEL", "custom-judge:latest")
    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, _, _ = asyncio.run(
        eval_run.run_eval(
            top_k=5,
            faithfulness_samples=6,
            router_strategies=("baseline",),
            cold_swap_samples=1,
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
                req = httpx.Request("POST", "http://127.0.0.1:11434/api/chat")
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
            if url.endswith("/api/embed"):
                return MockResponse({})
            if json["model"] == "qwen3:4b":
                return MockResponse({"error": "out of memory"}, status_code=500)
            messages = json["messages"]
            assert isinstance(messages, list)
            if not messages:
                return MockResponse({"message": {"content": ""}})
            user_msg = messages[-1]["content"]
            inner = user_msg.split("<user_query>\n", 1)[1].rsplit("\n</user_query>", 1)[0]
            return MockResponse({"message": {"content": route_lookup.get(inner, "pdf_qa")}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, json_path, md_path = asyncio.run(
        eval_run.run_eval(
            top_k=5,
            answer_model="qwen3:4b",
            judge_model="qwen3:4b",
            router_strategies=("baseline",),
            cold_swap_samples=1,
            results_dir=tmp_path / "results",
        )
    )
    assert json_path.exists() and md_path.exists()
    assert report["rag"]["faithfulness"]["status"] == "failed_ollama_error"
    assert report["rag"]["faithfulness"]["mean_score"] is None
    assert report["router"]["status"] == "completed"
    assert report["router"]["accuracy"] == 1.0


def test_summarize_latencies_omits_p95_under_20_and_excludes_outliers_over_60s() -> None:
    small = metrics.summarize_latencies([1000.0, 2000.0, 3000.0, 598_475.8, 4000.0])
    assert small["n"] == 5
    assert small["n_used"] == 4
    assert small["p50"] == 2500.0
    assert small["p95"] is None
    assert small["outlier_count"] == 1
    assert small["outliers_ms"] == [598475.8]

    large = metrics.summarize_latencies([float(i * 100) for i in range(1, 21)])
    assert large["n"] == 20
    assert large["n_used"] == 20
    assert large["p95"] is not None


def test_eval_run_error_analysis_and_anthropic_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert config.ROUTER_STRATEGY == "hybrid"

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
            return MockResponse({"models": [{"name": "qwen3:1.7b"}]})

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if url.endswith("/api/embed"):
                return MockResponse({})
            if url.endswith("/v1/messages"):
                return MockResponse(
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": "127.0.0.1 8000 X-API-Key Bearer require_api_key "
                                "allow_credentials GET POST OPTIONS 1000 200 5",
                            }
                        ],
                        "usage": {"input_tokens": 20, "output_tokens": 10},
                    }
                )
            messages = json["messages"]
            assert isinstance(messages, list)
            if not messages:
                return MockResponse({"message": {"content": ""}})
            system_msg = messages[0]["content"]
            if "intent classifier" in system_msg:
                return MockResponse({"message": {"content": "pdf_qa"}})
            if "evaluation judge" in system_msg:
                return MockResponse(
                    {"message": {"content": '{"verdict": "incorrect", "reason": "Missing."}'}}
                )
            return MockResponse(
                {"message": {"content": "127.0.0.1 8000 X-API-Key Bearer require_api_key"}}
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")

    skip_report, _, skip_md = asyncio.run(
        eval_run.run_eval(
            top_k=5,
            faithfulness_samples=4,
            answer_provider="anthropic",
            router_strategies=("baseline",),
            cold_swap_samples=1,
            error_analysis=True,
            results_dir=tmp_path / "skip_key",
        )
    )
    assert (
        skip_report["rag"]["answer_comparisons"]["anthropic"]["status"]
        == "skipped_no_anthropic_api_key"
    )
    skip_md_text = skip_md.read_text(encoding="utf-8")
    assert "N/A (skipped_no_anthropic_api_key)" in skip_md_text
    assert "## Reference Judge Agreement vs Human Labels" in skip_md_text
    ea_path = Path(skip_report["error_analysis_path"])
    assert ea_path.exists()
    ea_text = ea_path.read_text(encoding="utf-8")
    assert "## Failure Group Counts" in ea_text
    assert "## (i) Answer Not in Context (Retrieval/Chunking)" in ea_text
    assert "## (ii) Answer in Context but Failed (Generation / Refusal)" in ea_text
    assert "## Passed" in ea_text

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    anth_report, _, anth_md = asyncio.run(
        eval_run.run_eval(
            top_k=5,
            faithfulness_samples=4,
            answer_provider="anthropic",
            router_strategies=("baseline",),
            cold_swap_samples=1,
            results_dir=tmp_path / "with_key",
        )
    )
    anth_comp = anth_report["rag"]["answer_comparisons"]["anthropic"]
    assert anth_comp["status"] == "completed"
    assert anth_comp["answer_model"] == config.ANTHROPIC_ROUTER_MODEL
    assert anth_comp["judge_model"] == "qwen3:1.7b"
    assert anth_comp["mean_fact_match"] is not None
    assert anth_comp["legacy_fact_recall"] is not None
    anth_md_text = anth_md.read_text(encoding="utf-8")
    assert f"`{config.ANTHROPIC_ROUTER_MODEL}` (`anthropic`)" in anth_md_text
    assert "| `qwen3:1.7b` (`ollama`) | `qwen3:1.7b` |" in anth_md_text


def test_check_facts_in_context_uses_exact_formatted_context_and_catches_truncation() -> None:
    chunks = [
        {
            "text": "WidgetCache TTL defaults to 45 seconds across primary nodes.",
            "metadata": {"source": "widget_guide.pdf", "page": 1},
        },
        {
            "text": "Fallback egress proxy listens on port 9443 with mutual TLS.",
            "metadata": {"source": "widget_guide.pdf", "page": 2},
        },
    ]
    full_context = metrics.build_answer_context(chunks)
    full_check = metrics.check_facts_in_context(full_context, ["45 seconds", "9443"])
    assert full_check["all_facts_in_context"] is True
    assert full_check["facts_missing_from_context"] == []

    # Truncate exact formatted context before the second chunk's port fact.
    cutoff = full_context.index("port 9443")
    truncated_context = metrics.build_answer_context(chunks, max_context_chars=cutoff)
    trunc_check = metrics.check_facts_in_context(truncated_context, ["45 seconds", "9443"])
    assert trunc_check["all_facts_in_context"] is False
    assert trunc_check["facts_in_context"] == ["45 seconds"]
    assert trunc_check["facts_missing_from_context"] == ["9443"]


def test_detect_refusal_and_curated_fact_match_vs_legacy_on_synthetic_data() -> None:
    assert metrics.detect_refusal(
        "The retrieved documents do not provide details about retry backoff."
    )["is_refusal"] is True
    assert metrics.detect_refusal(
        "There is no information about hardware accelerators in the excerpts."
    )["is_refusal"] is True
    assert metrics.detect_refusal(
        "WidgetCache retains entries for 30 days in European-West."
    )["is_refusal"] is False

    curated_res = metrics.compute_curated_fact_match(
        "Snapshots stay in European-West for 30 days before archival.",
        [["EU-West", "European-West"], "30 days"],
    )
    assert curated_res["fact_match_score"] == 1.0
    assert curated_res["all_facts_present"] is True

    legacy_res = metrics.compute_deterministic_fact_match(
        "Snapshots stay in European-West for 30 days before archival.",
        "EU-West keeps snapshot archives for 30 days continuously.",
    )
    assert legacy_res["fact_match_score"] < 1.0
    assert "EU-West" in legacy_res["missing_facts"]


def test_judge_reference_based_and_human_agreement_synthetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_prompts: list[str] = []

    class MockResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return self._payload

    verdicts_queue = [
        '{"verdict": "correct", "reason": "Matches reference TTL."}',
        '{"verdict": "incorrect", "reason": "Wrong port number."}',
        '{"verdict": "refusal", "reason": "Model declined to answer."}',
    ]

    class MockAsyncClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "MockAsyncClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            assert json.get("think") is False
            messages = json["messages"]
            assert isinstance(messages, list)
            if not messages:
                return MockResponse({"message": {"content": ""}})
            seen_prompts.append(str(messages[-1]["content"]))
            return MockResponse({"message": {"content": verdicts_queue.pop(0)}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    v_ok = asyncio.run(
        metrics.judge_reference_based(
            "What is WidgetCache TTL?",
            "WidgetCache TTL is 45 seconds.",
            "The cache expires after 45 seconds.",
            judge_model="qwen3:1.7b",
            ollama_url="http://127.0.0.1:11434",
        )
    )
    assert v_ok == {"verdict": "correct", "score": 1.0, "reason": "Matches reference TTL."}
    assert "Expected Answer:" in seen_prompts[0]
    assert "Retrieved Context:" not in seen_prompts[0]

    v_bad = asyncio.run(
        metrics.judge_reference_based(
            "Which proxy port is used?",
            "Proxy listens on port 9443.",
            "Proxy listens on port 8080.",
            judge_model="qwen3:1.7b",
            ollama_url="http://127.0.0.1:11434",
        )
    )
    assert v_bad["verdict"] == "incorrect"
    assert v_bad["score"] == 0.0

    v_ref = asyncio.run(
        metrics.judge_reference_based(
            "Which cipher suite is used?",
            "TLS_AES_256_GCM_SHA384 is enforced.",
            "The retrieved documents do not mention a cipher suite.",
            judge_model="qwen3:1.7b",
            ollama_url="http://127.0.0.1:11434",
        )
    )
    assert v_ref["verdict"] == "refusal"
    assert v_ref["score"] == 0.0

    # Synthetic Cohen's kappa and template generation from synthetic error_analysis markdown.
    ea_md = (
        "# Error Analysis\n\n"
        "### `syn-01` (easy, `widget.pdf` p.1)\n\n"
        "- **Question:** What is TTL?\n"
        "- **Expected Answer:** TTL is 45 seconds.\n"
        "- **Generated Answer:** TTL is 45 seconds.\n"
        "- **Reference Judge:** verdict=`correct` (score=`1.0`) — Exact.\n\n"
        "### `syn-02` (hard, `widget.pdf` p.2)\n\n"
        "- **Question:** Which port?\n"
        "- **Expected Answer:** Port 9443.\n"
        "- **Generated Answer:** Not mentioned in context.\n"
        "- **Reference Judge:** verdict=`refusal` (score=`0.0`) — Declined.\n"
    )
    ea_path = tmp_path / "ea.md"
    ea_path.write_text(ea_md, encoding="utf-8")
    tpl_path = tmp_path / "human_labels.json"
    labels_gen.generate_human_labels_template(error_analysis_path=ea_path, output_path=tpl_path)
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
    assert len(tpl["items"]) == 2
    assert all(item["human_label"] is None for item in tpl["items"])

    # Fill synthetic human labels and verify agreement computation.
    tpl["items"][0]["human_label"] = "correct"
    tpl["items"][1]["human_label"] = "refusal"
    agr = metrics.compute_judge_agreement(
        tpl["items"],
        {"syn-01": "correct", "syn-02": "refusal"},
    )
    assert agr["status"] == "completed"
    assert agr["num_labeled"] == 2
    assert agr["percent_agreement"] == 1.0
    assert agr["cohens_kappa"] == 1.0
    assert metrics.compute_cohens_kappa(
        ["correct", "incorrect", "refusal", "correct"],
        ["correct", "refusal", "refusal", "correct"],
    ) == 0.6


def test_error_analysis_splits_truncation_refusal_and_unanswerable_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sampled_items = [
        {
            "id": "syn-pass",
            "pdf": "widget.pdf",
            "source_page": 1,
            "difficulty": "easy",
            "question": "What is WidgetCache TTL?",
            "expected_answer": "WidgetCache TTL is 45 seconds.",
            "required_facts": ["45 seconds"],
        },
        {
            "id": "syn-refuse",
            "pdf": "widget.pdf",
            "source_page": 1,
            "difficulty": "easy",
            "question": "What is the retry jitter cap?",
            "expected_answer": "Retry jitter cap is 12 seconds.",
            "required_facts": ["12 seconds"],
        },
        {
            "id": "syn-trunc",
            "pdf": "widget.pdf",
            "source_page": 2,
            "difficulty": "hard",
            "question": "Which port handles mutual TLS?",
            "expected_answer": "Mutual TLS listens on port 9443.",
            "required_facts": ["9443"],
        },
    ]
    unanswerable_items = [
        {
            "id": "syn-unans",
            "pdf": None,
            "source_page": None,
            "difficulty": "unanswerable",
            "question": "Which cold-backup tape vendor does WidgetCache require?",
            "expected_answer": "Unanswerable: not mentioned.",
            "required_facts": [],
        }
    ]
    rec_lookup = {
        "syn-pass": {"difficulty": "easy", "retrieval_ms": 1.0},
        "syn-refuse": {"difficulty": "easy", "retrieval_ms": 1.0},
        "syn-trunc": {"difficulty": "hard", "retrieval_ms": 1.0},
    }
    long_filler = "X" * 400
    primary_chunks = {
        "syn-pass": [
            {
                "text": "WidgetCache TTL is 45 seconds.",
                "metadata": {"source": "widget.pdf", "page": 1},
            }
        ],
        "syn-refuse": [
            {
                "text": "Retry jitter cap is 12 seconds.",
                "metadata": {"source": "widget.pdf", "page": 1},
            }
        ],
        "syn-trunc": [
            {
                "text": f"{long_filler} Mutual TLS listens on port 9443.",
                "metadata": {"source": "widget.pdf", "page": 2},
            }
        ],
        "syn-unans": [
            {
                "text": "WidgetCache TTL is 45 seconds.",
                "metadata": {"source": "widget.pdf", "page": 1},
            }
        ],
    }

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
            if not messages:
                return MockResponse({"message": {"content": ""}})
            system_msg = str(messages[0]["content"])
            user_msg = str(messages[-1]["content"])

            if "evaluation judge" in system_msg:
                if "syn-pass" in user_msg or "45 seconds" in user_msg:
                    return MockResponse(
                        {"message": {"content": '{"verdict": "correct", "reason": "OK."}'}}
                    )
                if "do not provide" in user_msg:
                    return MockResponse(
                        {"message": {"content": '{"verdict": "refusal", "reason": "Refused."}'}}
                    )
                return MockResponse(
                    {"message": {"content": '{"verdict": "incorrect", "reason": "Missing."}'}}
                )

            if "retry jitter cap" in user_msg:
                return MockResponse(
                    {"message": {"content": "The excerpts do not provide that information."}}
                )
            if "mutual TLS" in user_msg:
                return MockResponse({"message": {"content": "No port appears in context."}})
            if "cold-backup tape vendor" in user_msg:
                return MockResponse(
                    {"message": {"content": "There is no information on tape vendors."}}
                )
            return MockResponse({"message": {"content": "WidgetCache TTL is 45 seconds."}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    faith = asyncio.run(
        eval_run._run_answer_and_judge_suite(
            sampled_items=sampled_items,
            rec_lookup=rec_lookup,
            primary_chunks=primary_chunks,
            top_k=5,
            answer_provider="ollama",
            answer_model="qwen3:1.7b",
            judge_model="qwen3:1.7b",
            ollama_url="http://127.0.0.1:11434",
            ollama_available=True,
            primary_embedder="hash",
            max_context_chars=260,
        )
    )
    unans = asyncio.run(
        eval_run._run_unanswerable_abstention_suite(
            unanswerable_items=unanswerable_items,
            retrieval_ms_by_qid={"syn-unans": 1.0},
            primary_chunks=primary_chunks,
            top_k=5,
            answer_provider="ollama",
            answer_model="qwen3:1.7b",
            ollama_url="http://127.0.0.1:11434",
            ollama_available=True,
            primary_embedder="hash",
        )
    )

    assert faith["completed_samples"] == 3
    assert faith["headline_correct_count"] == 1
    assert faith["headline_accuracy"] == round(1 / 3, 4)
    assert faith["non_refusal_count"] == 2  # syn-pass (correct) + syn-trunc (incorrect)
    assert faith["non_refusal_accuracy"] == 0.5
    assert faith["answer_in_context_count"] == 2
    assert faith["answer_in_context_rate"] == round(2 / 3, 4)
    assert faith["refusal_count"] == 1
    assert faith["refusal_when_answer_in_context_count"] == 1
    assert faith["refusal_when_answer_in_context_rate"] == 0.5
    assert faith["failure_group_counts"] == {
        "answer_not_in_context": 1,
        "answer_in_context_generation_fail": 1,
        "passed": 1,
    }
    assert unans["abstained_count"] == 1
    assert unans["abstention_accuracy"] == 1.0

    synthetic_report = {
        "timestamp": "synthetic",
        "embed_model": "nomic-embed-text",
        "rag": {"faithfulness": faith, "unanswerable": unans},
    }
    ea_md = eval_run.render_error_analysis_markdown(synthetic_report)
    assert "## (i) Answer Not in Context (Retrieval/Chunking)" in ea_md
    assert "### `syn-trunc`" in ea_md
    assert "### `syn-refuse`" in ea_md
    assert "### `syn-pass`" in ea_md
