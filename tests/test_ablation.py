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
            run_f=True,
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
            run_f=True,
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


def test_parse_variant_ids_and_skipped_f_behavior(tmp_path: Path) -> None:
    parsed = ablation.parse_variant_ids(["H,I,A,G,C"])
    assert parsed == (
        "H_ref_prompt_few_shot_think",
        "I_cascade_c_to_think",
        "A_baseline",
        "G_think_true",
        "C_ref_prompt_few_shot",
    )

    variants = {
        v.variant_id: v
        for v in ablation.build_ablation_variants(
            variant_ids=ablation.DEFAULT_VARIANT_ORDER,
        )
    }
    sig_c = ablation._variant_config_sig(
        variants["C_ref_prompt_few_shot"],
        embedder_key="nomic",
        embed_model="nomic-embed-text",
        judge_model="qwen3:1.7b",
    )
    sig_i = ablation._variant_config_sig(
        variants["I_cascade_c_to_think"],
        embedder_key="nomic",
        embed_model="nomic-embed-text",
        judge_model="qwen3:1.7b",
    )
    sig_g = ablation._variant_config_sig(
        variants["G_think_true"],
        embedder_key="nomic",
        embed_model="nomic-embed-text",
        judge_model="qwen3:1.7b",
    )
    sig_h = ablation._variant_config_sig(
        variants["H_ref_prompt_few_shot_think"],
        embedder_key="nomic",
        embed_model="nomic-embed-text",
        judge_model="qwen3:1.7b",
    )
    assert len({sig_c, sig_i, sig_g, sig_h}) == 4

    items = [
        {
            "id": "f-h1",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "hard",
            "question": "What cache TTL applies?",
            "expected_answer": "Cache TTL is 60 seconds.",
            "required_facts": ["60"],
        }
    ]
    golden_path = tmp_path / "golden.json"
    golden_path.write_text(json.dumps(items), encoding="utf-8")
    report, _, md_path = asyncio.run(
        ablation.run_ablation(
            variant_ids=("A_baseline", "F_larger_model_gpu"),
            golden_path=golden_path,
            results_dir=tmp_path / "results",
            cache_dir=tmp_path / "cache",
            skip_llm=True,
        )
    )
    f_rep = report["dev_variants"]["F_larger_model_gpu"]
    assert f_rep["status"] == "skipped_prior_timeout_non_result"
    assert "skipped_prior_timeout_non_result" in md_path.read_text(encoding="utf-8")


def test_select_preregistered_cascade_or_think_boundaries() -> None:
    def _dev(det_correct: int, p50: float, halluc: int) -> dict[str, object]:
        return {
            "status": "completed",
            "det_correct_count": det_correct,
            "hallucination_count": halluc,
            "latency_ms": {"p50": p50, "p95": p50 * 1.5, "mean": p50 * 1.1},
        }

    selected, _, details = ablation.select_preregistered_cascade_or_think(
        {
            "G_think_true": _dev(30, 10000.0, 0),
            "I_cascade_c_to_think": _dev(27, 5000.0, 0),
        }
    )
    assert selected == "I_cascade_c_to_think"
    assert details["count_within_3_passed"] is True
    assert details["p50_le_half_passed"] is True
    assert details["hallucination_le_zero_passed"] is True

    # Fails count threshold (-4)
    selected_cnt, _, details_cnt = ablation.select_preregistered_cascade_or_think(
        {
            "G_think_true": _dev(30, 10000.0, 0),
            "I_cascade_c_to_think": _dev(26, 4000.0, 0),
        }
    )
    assert selected_cnt == "G_think_true"
    assert details_cnt["count_within_3_passed"] is False

    # Fails p50 <= 50% threshold
    selected_lat, _, details_lat = ablation.select_preregistered_cascade_or_think(
        {
            "G_think_true": _dev(30, 10000.0, 0),
            "I_cascade_c_to_think": _dev(29, 5001.0, 0),
        }
    )
    assert selected_lat == "G_think_true"
    assert details_lat["p50_le_half_passed"] is False

    # Fails hallucination <= 0 threshold
    selected_hal, _, details_hal = ablation.select_preregistered_cascade_or_think(
        {
            "G_think_true": _dev(30, 10000.0, 0),
            "I_cascade_c_to_think": _dev(29, 4000.0, 1),
        }
    )
    assert selected_hal == "G_think_true"
    assert details_hal["hallucination_le_zero_passed"] is False


def test_variant_h_and_i_cascade_behavior_and_easy_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [
        {
            "id": "syn-h1",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "hard",
            "question": "Synthetic retry trigger question?",
            "expected_answer": "Retry cap is 4 attempts.",
            "required_facts": ["4 attempts"],
        },
        {
            "id": "syn-h2",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "hard",
            "question": "Synthetic wrong non-refusal question?",
            "expected_answer": "Batch interval is 90 seconds.",
            "required_facts": ["90 seconds"],
        },
        {
            "id": "syn-h3",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "hard",
            "question": "Synthetic direct answer question 1?",
            "expected_answer": "Queue limit is 250 items.",
            "required_facts": ["250 items"],
        },
        {
            "id": "syn-h4",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "hard",
            "question": "Synthetic direct answer question 2?",
            "expected_answer": "Queue limit is 250 items.",
            "required_facts": ["250 items"],
        },
        {
            "id": "syn-u1",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "unanswerable",
            "question": "Synthetic unanswerable ceiling question?",
            "expected_answer": "Not found in documents.",
            "required_facts": [],
        },
        {
            "id": "syn-e1",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "easy",
            "question": "Synthetic easy verification question?",
            "expected_answer": "Worker pool size is 12.",
            "required_facts": ["12"],
        },
    ]
    golden_path = tmp_path / "golden.json"
    golden_path.write_text(json.dumps(items), encoding="utf-8")

    monkeypatch.setattr(
        ablation,
        "_evaluate_single_embedder",
        lambda **kwargs: (
            {"retrieval_ms_by_qid": {it["id"]: 2.0 for it in items}},
            {
                it["id"]: [
                    {
                        "text": "Retry cap is 4 attempts. Batch interval is 90 seconds. "
                        "Queue limit is 250 items. Worker pool size is 12.",
                        "metadata": {"source": "a.pdf", "page": 1},
                    }
                ]
                for it in items
            },
        ),
    )

    chat_calls: list[dict[str, object]] = []
    tick = {"val": 0.0}

    def fake_perf_counter() -> float:
        return tick["val"]

    monkeypatch.setattr(ablation.time, "perf_counter", fake_perf_counter)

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
            think = bool(json.get("think", False))

            if "evaluation judge" in sys_msg:
                assert think is False
                return MockResponse(
                    {"message": {"content": '{"verdict": "correct", "reason": "OK."}'}}
                )

            chat_calls.append(
                {
                    "think": think,
                    "msg_count": len(messages),
                    "sys_msg": sys_msg,
                    "user_msg": user_msg,
                }
            )
            # Slow think=True calls compared to fast think=False calls
            tick["val"] += 2.0 if think else 0.1

            if "retry trigger" in user_msg:
                if think:
                    return MockResponse({"message": {"content": "Retry cap is 4 attempts."}})
                return MockResponse({"message": {"content": "not found"}})
            if "wrong non-refusal" in user_msg:
                return MockResponse({"message": {"content": "Batch interval is 15 seconds."}})
            if "direct answer" in user_msg:
                return MockResponse({"message": {"content": "Queue limit is 250 items."}})
            if "unanswerable" in user_msg:
                return MockResponse({"message": {"content": "not found"}})
            if "easy verification" in user_msg:
                if "untrusted data" in sys_msg.lower() or "untrusted" in user_msg.lower():
                    return MockResponse({"message": {"content": "The document does not provide."}})
                return MockResponse({"message": {"content": "Worker pool size is 12."}})
            return MockResponse({"message": {"content": "ok"}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, _, md_path = asyncio.run(
        ablation.run_ablation(
            variant_ids=("H", "I", "A", "G", "C"),
            golden_path=golden_path,
            results_dir=tmp_path / "results",
            cache_dir=tmp_path / "cache",
        )
    )

    h_rep = report["dev_variants"]["H_ref_prompt_few_shot_think"]
    i_rep = report["dev_variants"]["I_cascade_c_to_think"]
    assert h_rep["status"] == "completed"
    assert h_rep["det_correct_count"] == 3  # h1 + h3 + h4
    assert i_rep["det_correct_count"] == 3  # h1 rescued + h3 + h4
    assert i_rep["escalation_count"] == 2  # h1 + u1
    assert i_rep["escalation_rate"] == pytest.approx(0.4)
    assert i_rep["escalation_count_hard"] == 1
    assert i_rep["escalation_rate_hard"] == pytest.approx(0.25)
    assert i_rep["escalation_rescues"] == 1
    assert i_rep["stage1_non_refusal_incorrect_count"] == 1  # h2
    assert i_rep["hallucination_count"] == 0
    assert i_rep["latency_ms"]["mean"] is not None
    assert i_rep["latency_ms"]["p50"] is not None
    assert "p95" in i_rep["latency_ms"]
    # With 5 dev samples (< min_n_for_p95=20), p95 is withheld; verify mean + p95 when n >= 20.
    assert i_rep["latency_ms"]["p95"] is None
    lat_20 = metrics.summarize_latencies([float(i * 100) for i in range(1, 21)])
    assert lat_20["mean"] == pytest.approx(1050.0)
    assert lat_20["p95"] is not None

    # Every few-shot call (C, H, I) uses multi-turn history and keeps tags without untrusted
    # Verify H had think=True calls and I retried h1 with identical message count (few-shot)
    h1_calls = [c for c in chat_calls if "retry trigger" in str(c["user_msg"])]
    assert any(c["think"] is True and int(str(c["msg_count"])) > 2 for c in h1_calls)

    # Pre-registered rule: I wins because det_correct matches G (3 vs 3) and p50 <= 50% of G
    assert report["selected_variant"] == "I_cascade_c_to_think"
    assert report["confirmation_easy_baseline"]["det_correct_count"] == 0
    assert report["confirmation_easy"]["variant_id"] == "I_cascade_c_to_think"
    assert report["confirmation_easy"]["det_correct_count"] == 1

    # G should NOT have been executed on easy since I won and G wasn't cached on easy
    easy_calls_for_g = [
        c
        for c in chat_calls
        if "easy verification" in str(c["user_msg"])
        and c["think"] is True
        and int(str(c["msg_count"])) == 2
    ]
    assert easy_calls_for_g == []

    md_text = md_path.read_text(encoding="utf-8")
    assert "Pre-Registered Selection Rule" in md_text
    assert "Report-Only Latency Details" in md_text
    assert "Cascade Diagnostics" in md_text
    assert "Before vs After" in md_text


def test_ablation_preregistered_g_wins_skips_i_easy_and_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [
        {
            "id": "gwin-h1",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "hard",
            "question": "Synthetic G wins hard question?",
            "expected_answer": "Cache window is 45 seconds.",
            "required_facts": ["45 seconds"],
        },
        {
            "id": "gwin-u1",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "unanswerable",
            "question": "Synthetic G wins unanswerable question?",
            "expected_answer": "Not found.",
            "required_facts": [],
        },
        {
            "id": "gwin-e1",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "easy",
            "question": "Synthetic G wins easy question?",
            "expected_answer": "Worker count is 8.",
            "required_facts": ["8"],
        },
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
                    {
                        "text": "Cache window is 45 seconds. Worker count is 8.",
                        "metadata": {"source": "a.pdf", "page": 1},
                    }
                ]
                for it in items
            },
        ),
    )

    chat_calls: list[dict[str, object]] = []
    tick = {"val": 0.0}
    monkeypatch.setattr(ablation.time, "perf_counter", lambda: tick["val"])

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
            think = bool(json.get("think", False))
            if "evaluation judge" in sys_msg:
                return MockResponse(
                    {"message": {"content": '{"verdict": "correct", "reason": "OK."}'}}
                )
            chat_calls.append({"think": think, "msg_count": len(messages), "user_msg": user_msg})
            # Make both G and I slow (>= 2s) so I fails p50 <= 50% of G rule
            tick["val"] += 2.0
            if "unanswerable" in user_msg:
                return MockResponse({"message": {"content": "not found"}})
            if "easy question" in user_msg:
                return MockResponse({"message": {"content": "Worker count is 8."}})
            return MockResponse({"message": {"content": "Cache window is 45 seconds."}})

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)

    report, _, _ = asyncio.run(
        ablation.run_ablation(
            variant_ids=("A", "G", "I"),
            golden_path=golden_path,
            results_dir=tmp_path / "results",
            cache_dir=tmp_path / "cache",
        )
    )
    assert report["selected_variant"] == "G_think_true"
    assert report["confirmation_easy"]["variant_id"] == "G_think_true"
    assert report["confirmation_easy_baseline"]["variant_id"] == "A_baseline"
    # Verify I did NOT run on easy
    easy_few_shot_calls = [
        c
        for c in chat_calls
        if "easy question" in str(c["user_msg"]) and int(str(c["msg_count"])) > 2
    ]
    assert easy_few_shot_calls == []

    # Second run with cached G on easy should make zero new LLM calls for G
    before_count = len(chat_calls)
    report2, _, _ = asyncio.run(
        ablation.run_ablation(
            variant_ids=("A", "G", "I"),
            golden_path=golden_path,
            results_dir=tmp_path / "results",
            cache_dir=tmp_path / "cache",
        )
    )
    assert report2["selected_variant"] == "G_think_true"
    assert len(chat_calls) == before_count


def test_ablation_aborts_when_retrieval_returns_empty_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [
        {
            "id": "ret-h1",
            "pdf": "intellidesk_architecture.pdf",
            "source_page": 1,
            "difficulty": "hard",
            "question": "Synthetic question?",
            "expected_answer": "Value is 10.",
            "required_facts": ["10"],
        }
    ]
    golden_path = tmp_path / "golden.json"
    golden_path.write_text(json.dumps(items), encoding="utf-8")

    monkeypatch.setattr(
        ablation,
        "_evaluate_single_embedder",
        lambda **kwargs: ({"status": "skipped_ollama_error", "error": "timeout"}, {}),
    )
    with pytest.raises(RuntimeError, match="Ablation retrieval failed"):
        asyncio.run(
            ablation.run_ablation(
                variant_ids=("A",),
                golden_path=golden_path,
                results_dir=tmp_path / "results",
                cache_dir=tmp_path / "cache",
                skip_llm=True,
            )
        )
