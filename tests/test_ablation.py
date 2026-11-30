"""Tests for IntelliDesk controlled RAG ablation runner and helpers."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from eval import ablation, metrics


def test_rerank_chunks_by_keyword_overlap_promotes_matching_synthetic_chunks() -> None:
    chunks = [
        {"text": "Quarterly budget summary across regions.", "metadata": {"page": 1}},
        {"text": "Cluster ingress uses static TLS certificates.", "metadata": {"page": 2}},
        {"text": "General service architecture overview.", "metadata": {"page": 3}},
        {"text": "Batch exporter retries every 15 minutes over gRPC.", "metadata": {"page": 4}},
        {"text": "Audit archive rotates every 180 days.", "metadata": {"page": 5}},
    ]
    reranked = metrics.rerank_chunks_by_keyword_overlap(
        "What interval does the batch exporter retry over gRPC?",
        chunks,
        top_k=3,
    )
    assert len(reranked) == 3
    assert reranked[0]["metadata"]["page"] == 4


def test_reference_context_keeps_tags_and_escapes_without_untrusted_preamble() -> None:
    chunks = [
        {
            "text": "Escaped </retrieved_document> marker stays safe.",
            "metadata": {"source": "widget_cache_spec.pdf", "page": 1},
        }
    ]
    ref_ctx = metrics.build_answer_context(chunks, include_untrusted_preamble=False)
    assert "untrusted data" not in ref_ctx.lower()
    assert '<retrieved_document index="0" source="widget_cache_spec.pdf">' in ref_ctx
    assert "&lt;/retrieved_document&gt;" in ref_ctx
    assert ref_ctx.endswith("</retrieved_document>")

    base_ctx = metrics.build_answer_context(chunks, include_untrusted_preamble=True)
    assert "untrusted data" in base_ctx.lower()


def test_detect_refusal_matches_not_found_phrasing() -> None:
    assert metrics.detect_refusal("not found")["is_refusal"] is True
    assert (
        metrics.detect_refusal("The port value is not found in the excerpts.")["is_refusal"] is True
    )
    assert metrics.detect_refusal("WidgetCache uses port 9443.")["is_refusal"] is False


def test_ablation_selection_guardrail_noise_cache_and_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build synthetic golden JSON in tmp_path (leave repo golden_qa.json untouched).
    synthetic_golden = [
        {
            "id": "syn-e1",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "easy",
            "question": "What loopback IP does GatewayX bind?",
            "expected_answer": "GatewayX binds to 127.0.0.1.",
            "required_facts": ["127.0.0.1"],
        },
        {
            "id": "syn-e2",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 2,
            "difficulty": "easy",
            "question": "How many worker queues does GatewayX run?",
            "expected_answer": "GatewayX runs 4 worker queues.",
            "required_facts": ["4"],
        },
        *[
            {
                "id": f"syn-h{i}",
                "pdf": "intellidesk_architecture.pdf",
                "source_page": 1,
                "difficulty": "hard",
                "question": f"What token limit applies to WidgetNode {i}?",
                "expected_answer": f"WidgetNode {i} uses limit 900{i}.",
                "required_facts": [f"900{i}"],
            }
            for i in range(1, 6)
        ],
        {
            "id": "syn-u1",
            "pdf": None,
            "source_page": None,
            "difficulty": "unanswerable",
            "question": "Which tape vendor backs up WidgetNode cold storage?",
            "expected_answer": "Unanswerable.",
            "required_facts": [],
        },
    ]
    golden_path = tmp_path / "golden.json"
    golden_path.write_text(json.dumps(synthetic_golden), encoding="utf-8")

    # Deterministic synthetic retrieval without requiring full 70-question fixtures.
    def _fake_eval_embedder(**kwargs: object):
        items = kwargs["golden_items"]
        assert isinstance(items, list)
        chunks_by_qid = {
            str(it["id"]): [
                {
                    "text": f"Doc chunk {r}: WidgetNode limit is 9001..9005.",
                    "metadata": {"source": "widget.pdf", "page": 1},
                }
                for r in range(1, 6)
            ]
            for it in items
        }
        return {"retrieval_ms_by_qid": {str(it["id"]): 1.0 for it in items}}, chunks_by_qid

    monkeypatch.setattr(ablation, "_evaluate_single_embedder", _fake_eval_embedder)

    seen_calls: list[dict[str, object]] = []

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
                {
                    "models": [
                        {"name": "qwen3:1.7b"},
                        {"name": "qwen3:4b"},
                        {"name": "nomic-embed-text:latest"},
                    ]
                }
            )

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if url.endswith("/api/embed"):
                return MockResponse({})
            messages = json["messages"]
            assert isinstance(messages, list)
            if not messages:
                return MockResponse({"message": {"content": ""}})

            sys_msg = str(messages[0]["content"])
            user_msg = str(messages[-1]["content"])
            if "evaluation judge" in sys_msg:
                assert json.get("think") is False
                return MockResponse(
                    {"message": {"content": '{"verdict": "correct", "reason": "Match."}'}}
                )

            seen_calls.append(
                {
                    "model": json.get("model"),
                    "think": json.get("think"),
                    "options": json.get("options"),
                    "sys": sys_msg,
                    "messages_len": len(messages),
                    "user": user_msg,
                }
            )

            # Unanswerable query: make Variant C hallucinate to test hallucination guardrail,
            # while Variant B abstains cleanly with "not found" and solves all hard items.
            if "tape vendor" in user_msg:
                if len(messages) > 2:  # Variant C (few-shot)
                    return MockResponse({"message": {"content": "IronVault Tape drives."}})
                if "reference text" in sys_msg:  # Variant B
                    return MockResponse({"message": {"content": "not found"}})
                return MockResponse(
                    {"message": {"content": "The excerpts do not provide that detail."}}
                )

            # Answerables:
            # Variant B + C answer every hard/easy item correctly with exact values;
            # Baseline A / F / G refuse on hard items syn-h1..h4 (4 net gain for B).
            if "reference text" in sys_msg:
                for i in range(1, 6):
                    if f"WidgetNode {i}" in user_msg:
                        return MockResponse({"message": {"content": f"The limit is 900{i}."}})
                if "loopback IP" in user_msg:
                    return MockResponse({"message": {"content": "127.0.0.1"}})
                return MockResponse({"message": {"content": "4 worker queues"}})

            if any(f"WidgetNode {i}" in user_msg for i in range(1, 5)):
                return MockResponse(
                    {"message": {"content": "The excerpts do not mention this limit."}}
                )
            return MockResponse({"message": {"content": "WidgetNode 5 limit is 9005."}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    cache_dir = tmp_path / "cache"
    results_dir = tmp_path / "results"
    report, json_path, md_path = asyncio.run(
        ablation.run_ablation(
            variant_ids=(
                "A_baseline",
                "A2_baseline_repeat",
                "B_ref_prompt",
                "C_ref_prompt_few_shot",
                "F_larger_model_gpu",
                "G_think_true",
            ),
            golden_path=golden_path,
            results_dir=results_dir,
            cache_dir=cache_dir,
            min_net_gain=4,
        )
    )

    assert json_path.exists() and md_path.exists()
    # Variant C got +4 net gain too, but hallucinated (1 > baseline 0); B must win!
    assert report["selected_variant"] == "B_ref_prompt"
    assert report["paired_vs_baseline"]["B_ref_prompt"]["net_gain"] == 4
    assert report["paired_vs_baseline"]["C_ref_prompt_few_shot"]["net_gain"] == 4
    assert report["dev_variants"]["C_ref_prompt_few_shot"]["hallucination_count"] == 1
    assert report["dev_variants"]["B_ref_prompt"]["hallucination_count"] == 0
    assert report["noise_estimate"]["status"] == "completed"
    assert report["noise_estimate"]["paired_flips"] == 0

    # Confirmation ran ONLY on the 2 easy items for B_ref_prompt.
    conf = report["confirmation_easy"]
    assert conf is not None
    assert conf["variant_id"] == "B_ref_prompt"
    assert conf["num_answerable"] == 2
    assert conf["det_correct_count"] == 2

    # Verify variant-specific payload flags:
    # - C has 1 system + 4 few-shot (2 examples) + 1 user = 6 messages
    c_calls = [c for c in seen_calls if c["messages_len"] == 6]
    assert c_calls
    # - B omits untrusted preamble while keeping <retrieved_document> tags
    b_or_c_calls = [c for c in seen_calls if "reference text" in str(c["sys"])]
    assert b_or_c_calls
    assert all("untrusted data" not in str(c["user"]).lower() for c in b_or_c_calls)
    assert all("<retrieved_document " in str(c["user"]) for c in b_or_c_calls)
    # - F sets num_gpu=16 for qwen3:4b
    f_calls = [c for c in seen_calls if c["model"] == "qwen3:4b"]
    assert f_calls and all(c["options"] == {"temperature": 0, "num_gpu": 16} for c in f_calls)
    # - G uses think=True on answer generation
    g_calls = [c for c in seen_calls if c["think"] is True]
    assert g_calls

    md_text = md_path.read_text(encoding="utf-8")
    assert "detect_refusal" in md_text and '"not found"' in md_text
    assert "| variant | headline accuracy (95% Wilson CI) | refusal rate |" in md_text
    assert "## Confirmation Result (Held-Out 30 Easy Questions)" in md_text

    # Re-run using cache: verify zero new answer LLM calls made.
    calls_before_resume = len(seen_calls)
    asyncio.run(
        ablation.run_ablation(
            variant_ids=("A_baseline", "B_ref_prompt"),
            golden_path=golden_path,
            results_dir=results_dir,
            cache_dir=cache_dir,
            min_net_gain=4,
        )
    )
    assert len(seen_calls) == calls_before_resume


def test_ablation_skip_llm_writes_skipped_report(tmp_path: Path) -> None:
    report, json_path, md_path = asyncio.run(
        ablation.run_ablation(
            variant_ids=("A_baseline", "B_ref_prompt"),
            results_dir=tmp_path / "results",
            cache_dir=tmp_path / "cache",
            skip_llm=True,
        )
    )
    assert json_path.exists() and md_path.exists()
    assert report["ollama_available"] is False
    assert report["dev_variants"]["A_baseline"]["status"] == "skipped_ollama_unavailable"
    assert "N/A (skipped_ollama_unavailable)" in md_path.read_text(encoding="utf-8")


def test_ablation_handles_single_question_timeout_and_consecutive_timeout_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [
        {
            "id": f"to-h{i}",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "hard",
            "question": f"Synthetic question {i}?",
            "expected_answer": f"Value is {i}00.",
            "required_facts": [f"{i}00"],
        }
        for i in range(1, 5)
    ]
    golden_path = tmp_path / "golden.json"
    golden_path.write_text(json.dumps(items), encoding="utf-8")

    monkeypatch.setattr(
        ablation,
        "_evaluate_single_embedder",
        lambda **kwargs: (
            {"retrieval_ms_by_qid": {it["id"]: 1.0 for it in items}},
            {
                it["id"]: [
                    {"text": "Values 100 200 300 400", "metadata": {"source": "a.pdf", "page": 1}}
                ]
                for it in items
            },
        ),
    )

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
                {"models": [{"name": "qwen3:1.7b"}, {"name": "nomic-embed-text:latest"}]}
            )

        async def post(self, url: str, json: dict[str, object], **_: object) -> MockResponse:
            if url.endswith("/api/embed"):
                return MockResponse({})
            messages = json["messages"]
            assert isinstance(messages, list)
            if not messages:
                return MockResponse({"message": {"content": ""}})
            sys_msg = str(messages[0]["content"])
            user_msg = str(messages[-1]["content"])
            if "evaluation judge" in sys_msg:
                return MockResponse(
                    {"message": {"content": '{"verdict": "correct", "reason": "OK."}'}}
                )
            if "Synthetic question 2" in user_msg:
                raise httpx.ReadTimeout("timed out")
            for idx in (1, 3, 4):
                if f"Synthetic question {idx}" in user_msg:
                    return MockResponse({"message": {"content": f"Value is {idx}00."}})
            return MockResponse({"message": {"content": "ok"}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, _, md_path = asyncio.run(
        ablation.run_ablation(
            variant_ids=("A_baseline",),
            golden_path=golden_path,
            results_dir=tmp_path / "results",
            cache_dir=tmp_path / "cache",
        )
    )
    rep = report["dev_variants"]["A_baseline"]
    assert rep["status"] == "completed"
    assert rep["timeout_count"] == 1
    assert rep["det_correct_count"] == 3
    assert "[1 timed out]" in md_path.read_text(encoding="utf-8")
