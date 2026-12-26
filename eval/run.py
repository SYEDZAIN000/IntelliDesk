"""CLI runner for IntelliDesk evaluation (`python -m eval.run`)."""

import argparse
import asyncio
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

from backend import config as app_config
from backend.agents.router import (
    HYBRID_KNN_K,
    ROUTER_TRAIN_PATH,
    VALID_ROUTES,
    VALID_STRATEGIES,
    EmbeddingRouterIndex,
    classify_query_with_usage,
    load_router_train_examples,
)
from backend.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_OLLAMA_EMBED_MODEL,
    EVAL_ANSWER_MODEL,
    EVAL_JUDGE_MODEL,
    EVAL_ROUTER_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_ROUTER_MODEL,
    RETRIEVAL_TOP_K,
)
from backend.rag.retriever import (
    get_embedding_function,
    get_ephemeral_chroma_client,
    ingest_pdf,
    retrieve,
)
from eval.fixtures.generate_pdfs import SAMPLE_DOCUMENTS, generate_all_pdfs
from eval.metrics import (
    VALID_JUDGE_VERDICTS,
    build_answer_context,
    build_confusion_matrix,
    check_facts_in_context,
    compute_curated_fact_match,
    compute_deterministic_fact_match,
    compute_hit_at_k,
    compute_judge_agreement,
    detect_refusal,
    generate_grounded_answer,
    judge_reference_based,
    sample_balanced_questions,
    summarize_latencies,
    summarize_retrieval_hits,
    wilson_interval,
)

EVAL_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = EVAL_DIR / "fixtures"
PDF_DIR = FIXTURES_DIR / "pdfs"
GOLDEN_QA_PATH = FIXTURES_DIR / "golden_qa.json"
ROUTER_QUERIES_PATH = FIXTURES_DIR / "router_queries.json"
HUMAN_LABELS_PATH = FIXTURES_DIR / "human_labels.json"
RESULTS_DIR = EVAL_DIR / "results"
EMBEDDER_ORDER: tuple[str, ...] = ("hash", "ollama")


async def check_ollama_available(ollama_url: str, timeout: float = 10.0) -> tuple[bool, list[str]]:
    """Probe Ollama /api/tags to determine if local LLM inference is reachable."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(f"{ollama_url}/api/tags")
            resp.raise_for_status()
            models = [
                m.get("name", "")
                for m in resp.json().get("models", [])
                if isinstance(m, dict)
            ]
            return True, models
    except (httpx.HTTPError, ValueError):
        return False, []


def is_ollama_model_available(model_name: str, available_models: list[str]) -> bool:
    """Return True if model_name matches an entry returned by Ollama /api/tags."""
    target = model_name.strip()
    if not target:
        return False
    for raw in available_models:
        candidate = raw.strip()
        if candidate == target:
            return True
        if ":" not in target and candidate.startswith(f"{target}:"):
            return True
    return False


def _ensure_sample_pdfs(pdf_dir: Path = PDF_DIR) -> list[Path]:
    expected = [pdf_dir / name for name in SAMPLE_DOCUMENTS]
    if all(path.exists() for path in expected):
        return expected
    return generate_all_pdfs(pdf_dir)


async def _release_ollama_model(ollama_url: str, model_name: str) -> None:
    """Best-effort unload of an Ollama embedding model (`keep_alive=0`) to free VRAM."""
    if not model_name:
        return
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                f"{ollama_url.rstrip('/')}/api/embed",
                json={"model": model_name, "input": [], "keep_alive": 0},
            )
    except (httpx.HTTPError, ValueError):
        return


async def _release_ollama_chat_model(ollama_url: str, model_name: str) -> None:
    """Best-effort unload of an Ollama chat model (`keep_alive=0`) to free VRAM."""
    if not model_name:
        return
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                f"{ollama_url.rstrip('/')}/api/chat",
                json={"model": model_name, "messages": [], "keep_alive": 0},
            )
    except (httpx.HTTPError, ValueError):
        return


async def _warmup_ollama_chat_model(ollama_url: str, model_name: str) -> None:
    """Best-effort preload of an Ollama chat model so warm latency excludes cold load."""
    if not model_name:
        return
    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            await client.post(
                f"{ollama_url.rstrip('/')}/api/chat",
                json={"model": model_name, "messages": []},
            )
    except (httpx.HTTPError, ValueError):
        return


def _build_skipped_embedder_report(
    *,
    embedder_key: str,
    model_label: str,
    status: str,
    num_pdfs: int,
    golden_items: list[dict[str, Any]],
    error: str | None = None,
) -> dict[str, Any]:
    answerable_items = [
        item for item in golden_items if item.get("difficulty", "easy") != "unanswerable"
    ]
    easy_count = sum(1 for item in answerable_items if item.get("difficulty", "easy") == "easy")
    hard_count = sum(1 for item in answerable_items if item.get("difficulty", "easy") == "hard")
    total = len(answerable_items)

    def _empty_slice(count: int) -> dict[str, Any]:
        return {
            "num_questions": count,
            "hit_at_k": None,
            "retrieval_latency_ms": {"p50": None, "p95": None},
        }

    result: dict[str, Any] = {
        "status": status,
        "embedder": embedder_key,
        "embed_model": model_label,
        "num_pdfs": num_pdfs,
        "ingested_chunks": 0,
        "num_questions": total,
        "hit_at_k": None,
        "retrieval_latency_ms": {"p50": None, "p95": None},
        "splits": {
            "easy": _empty_slice(easy_count),
            "hard": _empty_slice(hard_count),
            "all": _empty_slice(total),
        },
        "questions": [],
        "retrieval_ms_by_qid": {},
    }
    if error:
        result["error"] = error
    return result


def _evaluate_single_embedder(
    *,
    embedder_key: str,
    embed_model: str,
    ollama_url: str,
    pdf_paths: list[Path],
    golden_items: list[dict[str, Any]],
    top_k: int,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Run ingestion and top-k retrieval for one embedder across golden questions."""
    model_label = "intellidesk_local_hash" if embedder_key == "hash" else embed_model
    k_values = tuple(sorted({1, 3, 5, top_k}))
    embed_fn = get_embedding_function(
        embedder_key,
        ollama_url=ollama_url,
        embed_model=embed_model,
    )

    chroma_client = get_ephemeral_chroma_client()
    collection_name = f"eval_golden_{embedder_key}_{int(time.time() * 1000)}"

    ingested_chunks = 0
    per_question: list[dict[str, Any]] = []
    chunks_by_qid: dict[str, list[dict[str, Any]]] = {}
    retrieval_ms_by_qid: dict[str, float] = {}

    try:
        for pdf_path in pdf_paths:
            ingested_chunks += ingest_pdf(
                pdf_path,
                collection_name=collection_name,
                client=chroma_client,
                embedding_function=embed_fn,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )

        for item in golden_items:
            t0 = time.perf_counter()
            chunks = retrieve(
                item["question"],
                top_k=max(top_k, 5),
                collection_name=collection_name,
                client=chroma_client,
                embedding_function=embed_fn,
            )
            retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            chunks_by_qid[item["id"]] = chunks
            retrieval_ms_by_qid[item["id"]] = retrieval_ms

            difficulty = item.get("difficulty", "easy")
            if difficulty == "unanswerable":
                continue

            record: dict[str, Any] = {
                "id": item["id"],
                "pdf": item["pdf"],
                "source_page": item["source_page"],
                "difficulty": difficulty,
                "retrieval_ms": retrieval_ms,
                "hits": {},
            }
            for k_val in k_values:
                d_hit, p_hit = compute_hit_at_k(chunks, item["pdf"], item["source_page"], k_val)
                record["hits"][f"@{k_val}"] = {"doc": d_hit, "page": p_hit}
            per_question.append(record)
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        if embedder_key == "ollama":
            return (
                _build_skipped_embedder_report(
                    embedder_key=embedder_key,
                    model_label=model_label,
                    status="skipped_ollama_error",
                    num_pdfs=len(pdf_paths),
                    golden_items=golden_items,
                    error=str(exc),
                ),
                {},
            )
        raise

    easy_records = [r for r in per_question if r["difficulty"] == "easy"]
    hard_records = [r for r in per_question if r["difficulty"] == "hard"]
    easy_summary = summarize_retrieval_hits(easy_records, ks=k_values)
    hard_summary = summarize_retrieval_hits(hard_records, ks=k_values)
    all_summary = summarize_retrieval_hits(per_question, ks=k_values)

    report = {
        "status": "completed",
        "embedder": embedder_key,
        "embed_model": model_label,
        "num_pdfs": len(pdf_paths),
        "ingested_chunks": ingested_chunks,
        "num_questions": all_summary["num_questions"],
        "hit_at_k": all_summary["hit_at_k"],
        "retrieval_latency_ms": all_summary["retrieval_latency_ms"],
        "splits": {
            "easy": easy_summary,
            "hard": hard_summary,
            "all": all_summary,
        },
        "questions": per_question,
        "retrieval_ms_by_qid": retrieval_ms_by_qid,
    }
    return report, chunks_by_qid


def _classify_failure_group(
    *,
    all_facts_in_context: bool,
    is_refusal: bool,
    all_facts_present: bool,
    judge_verdict: str | None,
) -> str:
    if not all_facts_in_context:
        return "answer_not_in_context"
    if (
        is_refusal
        or not all_facts_present
        or (judge_verdict is not None and judge_verdict != "correct")
    ):
        return "answer_in_context_generation_fail"
    return "passed"


async def _run_answer_and_judge_suite(
    *,
    sampled_items: list[dict[str, Any]],
    rec_lookup: dict[str, dict[str, Any]],
    primary_chunks: dict[str, list[dict[str, Any]]],
    top_k: int,
    answer_provider: str,
    answer_model: str,
    judge_model: str,
    ollama_url: str,
    ollama_available: bool,
    primary_embedder: str,
    max_context_chars: int | None = None,
) -> dict[str, Any]:
    """Run answer generation, context fact checks, refusal detection, and reference judge."""
    sampled_easy = sum(1 for item in sampled_items if item.get("difficulty", "easy") == "easy")
    sampled_hard = sum(1 for item in sampled_items if item.get("difficulty", "easy") == "hard")

    def _skipped(status: str, error: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": status,
            "embedder": primary_embedder,
            "answer_provider": answer_provider,
            "answer_model": answer_model,
            "judge_model": judge_model,
            "sample_size": len(sampled_items),
            "completed_samples": 0,
            "easy_samples": sampled_easy,
            "hard_samples": sampled_hard,
            "headline_correct_count": None,
            "headline_accuracy": None,
            "headline_accuracy_ci95": None,
            "non_refusal_count": 0,
            "non_refusal_correct_count": None,
            "non_refusal_accuracy": None,
            "mean_score": None,
            "refusal_count": None,
            "refusal_rate": None,
            "refusal_ci95": None,
            "answer_in_context_count": None,
            "answer_in_context_rate": None,
            "answer_in_context_ci95": None,
            "refusal_when_answer_in_context_count": None,
            "refusal_when_answer_in_context_rate": None,
            "judge_verdict_counts": None,
            "mean_fact_match": None,
            "legacy_fact_recall": None,
            "legacy_fact_pass_count": None,
            "legacy_fact_pass_rate": None,
            "fact_pass_count": None,
            "fact_pass_rate": None,
            "fact_pass_ci95": None,
            "failure_group_counts": None,
            "end_to_end_latency_ms": summarize_latencies([]),
            "questions": [],
        }
        if error:
            payload["error"] = error
        return payload

    if answer_provider == "ollama" and not ollama_available:
        return _skipped("skipped_ollama_unavailable")
    if answer_provider == "anthropic":
        api_key = (
            os.getenv("ANTHROPIC_API_KEY", "").strip() or app_config.ANTHROPIC_API_KEY
        ).strip()
        if not api_key:
            return _skipped("skipped_no_anthropic_api_key")

    e2e_latencies_ms: list[float] = []
    curated_fact_scores: list[float] = []
    legacy_fact_scores: list[float] = []
    curated_fact_pass_count = 0
    legacy_fact_pass_count = 0
    answer_in_context_count = 0
    refusal_count = 0
    refusal_in_context_count = 0
    verdict_counts: dict[str, int] = {v: 0 for v in VALID_JUDGE_VERDICTS}
    non_refusal_correct_count = 0
    non_refusal_judged_count = 0
    records: list[dict[str, Any]] = []
    group_counts: dict[str, int] = {
        "answer_not_in_context": 0,
        "answer_in_context_generation_fail": 0,
        "passed": 0,
    }
    status = "completed"
    err_msg: str | None = None

    for item in sampled_items:
        qid = item["id"]
        rec = rec_lookup[qid]
        chunks = primary_chunks.get(qid, [])[:top_k]
        retrieved_top_5 = [
            {
                "rank": idx + 1,
                "source": (chunk.get("metadata") or {}).get("source", "unknown"),
                "page": (chunk.get("metadata") or {}).get("page"),
                "hit": (
                    (chunk.get("metadata") or {}).get("source") == item["pdf"]
                    and (chunk.get("metadata") or {}).get("page") == item["source_page"]
                ),
            }
            for idx, chunk in enumerate(chunks[:5])
        ]
        retrieval_page_hit = any(entry["hit"] for entry in retrieved_top_5)
        answer_context = build_answer_context(chunks, max_context_chars=max_context_chars)
        required_facts = item.get("required_facts") or []
        context_check = check_facts_in_context(answer_context, required_facts)

        answer = ""
        verdict: dict[str, Any] = {"verdict": None, "score": None, "reason": ""}
        e2e_ms: float | None = None
        fatal_error = False
        for attempt in range(2):
            try:
                t_e2e_start = time.perf_counter()
                answer = await generate_grounded_answer(
                    item["question"],
                    chunks,
                    context=answer_context,
                    answer_model=answer_model,
                    ollama_url=ollama_url,
                    answer_provider=answer_provider,
                )
                e2e_ms = rec["retrieval_ms"] + (time.perf_counter() - t_e2e_start) * 1000.0
                if ollama_available:
                    verdict = await judge_reference_based(
                        item["question"],
                        item["expected_answer"],
                        answer,
                        judge_model=judge_model,
                        ollama_url=ollama_url,
                    )
                else:
                    verdict = {
                        "verdict": None,
                        "score": None,
                        "reason": "skipped_ollama_unavailable",
                    }
                break
            except (HTTPException, httpx.HTTPError, ValueError) as exc:
                msg = str(exc.detail if isinstance(exc, HTTPException) else exc)
                is_transient = isinstance(exc, ValueError) or (
                    isinstance(exc, HTTPException) and "empty response" in msg.lower()
                )
                if is_transient and attempt == 0:
                    continue
                if is_transient:
                    verdict = {"verdict": None, "score": None, "reason": f"transient_error: {msg}"}
                    break
                status = (
                    "failed_anthropic_error"
                    if answer_provider == "anthropic"
                    else "failed_ollama_error"
                )
                err_msg = msg
                fatal_error = True
                break

        if fatal_error:
            break

        refusal_check = detect_refusal(answer)
        judge_verdict = verdict.get("verdict")
        is_refusal = bool(refusal_check["is_refusal"] or judge_verdict == "refusal")
        curated_check = compute_curated_fact_match(answer, required_facts)
        legacy_check = compute_deterministic_fact_match(answer, item["expected_answer"])

        if e2e_ms is not None:
            e2e_latencies_ms.append(e2e_ms)
        if judge_verdict in verdict_counts:
            verdict_counts[str(judge_verdict)] += 1
        if is_refusal:
            refusal_count += 1
        elif verdict.get("score") is not None:
            non_refusal_judged_count += 1
            if judge_verdict == "correct":
                non_refusal_correct_count += 1

        if context_check["all_facts_in_context"]:
            answer_in_context_count += 1
            if is_refusal:
                refusal_in_context_count += 1

        curated_fact_scores.append(curated_check["fact_match_score"])
        if curated_check["all_facts_present"]:
            curated_fact_pass_count += 1

        legacy_fact_scores.append(legacy_check["fact_match_score"])
        if legacy_check["all_facts_present"]:
            legacy_fact_pass_count += 1

        group = _classify_failure_group(
            all_facts_in_context=context_check["all_facts_in_context"],
            is_refusal=is_refusal,
            all_facts_present=curated_check["all_facts_present"],
            judge_verdict=judge_verdict,
        )
        group_counts[group] += 1

        records.append(
            {
                "id": qid,
                "pdf": item["pdf"],
                "source_page": item["source_page"],
                "difficulty": rec["difficulty"],
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "required_facts": curated_check["required_facts"],
                "expected_facts": curated_check["required_facts"],
                "retrieved_top_5": retrieved_top_5,
                "retrieval_page_hit_at_5": retrieval_page_hit,
                "context_check": context_check,
                "generated_answer": answer,
                "refusal_check": refusal_check,
                "is_refusal": is_refusal,
                "faithfulness": verdict,
                "fact_check": curated_check,
                "legacy_fact_check": legacy_check,
                "failure_group": group,
                "e2e_ms": round(e2e_ms, 3) if e2e_ms is not None else None,
            }
        )

    if ollama_available and answer_provider == "ollama":
        await _release_ollama_chat_model(ollama_url, answer_model)
    if ollama_available and (answer_provider != "ollama" or judge_model != answer_model):
        await _release_ollama_chat_model(ollama_url, judge_model)

    completed_n = len(records)
    judged_total = sum(verdict_counts.values())
    headline_correct = verdict_counts["correct"] if judged_total else 0
    headline_accuracy = (
        round(headline_correct / completed_n, 4) if (completed_n and judged_total) else None
    )
    headline_ci = (
        wilson_interval(headline_correct, completed_n) if (completed_n and judged_total) else None
    )

    non_refusal_acc = (
        round(non_refusal_correct_count / non_refusal_judged_count, 4)
        if non_refusal_judged_count
        else None
    )
    fact_pass_ci = wilson_interval(curated_fact_pass_count, completed_n) if completed_n else None
    refusal_ci = wilson_interval(refusal_count, completed_n) if completed_n else None
    context_ci = wilson_interval(answer_in_context_count, completed_n) if completed_n else None

    result: dict[str, Any] = {
        "status": status,
        "embedder": primary_embedder,
        "answer_provider": answer_provider,
        "answer_model": answer_model,
        "judge_model": judge_model,
        "sample_size": len(sampled_items),
        "completed_samples": completed_n,
        "easy_samples": sampled_easy,
        "hard_samples": sampled_hard,
        "headline_correct_count": headline_correct if judged_total else None,
        "headline_accuracy": headline_accuracy,
        "headline_accuracy_ci95": [headline_ci[0], headline_ci[1]] if headline_ci else None,
        "non_refusal_count": non_refusal_judged_count,
        "non_refusal_correct_count": (
            non_refusal_correct_count if non_refusal_judged_count else None
        ),
        "non_refusal_accuracy": non_refusal_acc,
        "mean_score": non_refusal_acc,
        "refusal_count": refusal_count if completed_n else None,
        "refusal_rate": round(refusal_count / completed_n, 4) if completed_n else None,
        "refusal_ci95": [refusal_ci[0], refusal_ci[1]] if refusal_ci else None,
        "answer_in_context_count": answer_in_context_count if completed_n else None,
        "answer_in_context_rate": (
            round(answer_in_context_count / completed_n, 4) if completed_n else None
        ),
        "answer_in_context_ci95": [context_ci[0], context_ci[1]] if context_ci else None,
        "refusal_when_answer_in_context_count": (
            refusal_in_context_count if completed_n else None
        ),
        "refusal_when_answer_in_context_rate": (
            round(refusal_in_context_count / answer_in_context_count, 4)
            if answer_in_context_count
            else None
        ),
        "judge_verdict_counts": verdict_counts if judged_total else None,
        "mean_fact_match": (
            round(sum(curated_fact_scores) / len(curated_fact_scores), 4)
            if curated_fact_scores
            else None
        ),
        "fact_pass_count": curated_fact_pass_count if completed_n else None,
        "fact_pass_rate": round(curated_fact_pass_count / completed_n, 4) if completed_n else None,
        "fact_pass_ci95": [fact_pass_ci[0], fact_pass_ci[1]] if fact_pass_ci else None,
        "legacy_fact_recall": (
            round(sum(legacy_fact_scores) / len(legacy_fact_scores), 4)
            if legacy_fact_scores
            else None
        ),
        "legacy_fact_pass_count": legacy_fact_pass_count if completed_n else None,
        "legacy_fact_pass_rate": (
            round(legacy_fact_pass_count / completed_n, 4) if completed_n else None
        ),
        "failure_group_counts": group_counts if completed_n else None,
        "end_to_end_latency_ms": summarize_latencies(e2e_latencies_ms),
        "questions": records,
    }
    if err_msg:
        result["error"] = err_msg
    return result


async def _run_unanswerable_abstention_suite(
    *,
    unanswerable_items: list[dict[str, Any]],
    retrieval_ms_by_qid: dict[str, float],
    primary_chunks: dict[str, list[dict[str, Any]]],
    top_k: int,
    answer_provider: str,
    answer_model: str,
    ollama_url: str,
    ollama_available: bool,
    primary_embedder: str,
    max_context_chars: int | None = None,
) -> dict[str, Any]:
    """Evaluate abstention accuracy separately on unanswerable in-domain questions."""
    def _skipped(status: str, error: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": status,
            "embedder": primary_embedder,
            "answer_provider": answer_provider,
            "answer_model": answer_model,
            "total_unanswerable": len(unanswerable_items),
            "completed_samples": 0,
            "abstained_count": None,
            "hallucinated_count": None,
            "abstention_accuracy": None,
            "abstention_ci95": None,
            "end_to_end_latency_ms": summarize_latencies([]),
            "questions": [],
        }
        if error:
            payload["error"] = error
        return payload

    if not unanswerable_items:
        return _skipped("skipped_no_unanswerable_items")
    if answer_provider == "ollama" and not ollama_available:
        return _skipped("skipped_ollama_unavailable")
    if answer_provider == "anthropic":
        api_key = (
            os.getenv("ANTHROPIC_API_KEY", "").strip() or app_config.ANTHROPIC_API_KEY
        ).strip()
        if not api_key:
            return _skipped("skipped_no_anthropic_api_key")

    e2e_latencies_ms: list[float] = []
    abstained_count = 0
    records: list[dict[str, Any]] = []
    status = "completed"
    err_msg: str | None = None

    for item in unanswerable_items:
        qid = item["id"]
        chunks = primary_chunks.get(qid, [])[:top_k]
        answer_context = build_answer_context(chunks, max_context_chars=max_context_chars)
        answer = ""
        e2e_ms: float | None = None
        fatal_error = False

        for attempt in range(2):
            try:
                t0 = time.perf_counter()
                answer = await generate_grounded_answer(
                    item["question"],
                    chunks,
                    context=answer_context,
                    answer_model=answer_model,
                    ollama_url=ollama_url,
                    answer_provider=answer_provider,
                )
                e2e_ms = retrieval_ms_by_qid.get(qid, 0.0) + (time.perf_counter() - t0) * 1000.0
                break
            except (HTTPException, httpx.HTTPError, ValueError) as exc:
                msg = str(exc.detail if isinstance(exc, HTTPException) else exc)
                is_transient = isinstance(exc, ValueError) or (
                    isinstance(exc, HTTPException) and "empty response" in msg.lower()
                )
                if is_transient and attempt == 0:
                    continue
                status = (
                    "failed_anthropic_error"
                    if answer_provider == "anthropic"
                    else "failed_ollama_error"
                )
                err_msg = msg
                fatal_error = True
                break

        if fatal_error:
            break

        refusal_check = detect_refusal(answer)
        abstained = bool(refusal_check["is_refusal"])
        if abstained:
            abstained_count += 1
        if e2e_ms is not None:
            e2e_latencies_ms.append(e2e_ms)

        records.append(
            {
                "id": qid,
                "question": item["question"],
                "generated_answer": answer,
                "abstained": abstained,
                "matched_pattern": refusal_check["matched_pattern"],
                "e2e_ms": round(e2e_ms, 3) if e2e_ms is not None else None,
            }
        )

    if ollama_available and answer_provider == "ollama":
        await _release_ollama_chat_model(ollama_url, answer_model)

    completed_n = len(records)
    acc_ci = wilson_interval(abstained_count, completed_n) if completed_n else None
    result: dict[str, Any] = {
        "status": status,
        "embedder": primary_embedder,
        "answer_provider": answer_provider,
        "answer_model": answer_model,
        "total_unanswerable": len(unanswerable_items),
        "completed_samples": completed_n,
        "abstained_count": abstained_count if completed_n else None,
        "hallucinated_count": (completed_n - abstained_count) if completed_n else None,
        "abstention_accuracy": round(abstained_count / completed_n, 4) if completed_n else None,
        "abstention_ci95": [acc_ci[0], acc_ci[1]] if acc_ci else None,
        "end_to_end_latency_ms": summarize_latencies(e2e_latencies_ms),
        "questions": records,
    }
    if err_msg:
        result["error"] = err_msg
    return result


async def evaluate_judge_agreement(
    *,
    human_labels_path: Path = HUMAN_LABELS_PATH,
    ollama_available: bool,
    ollama_url: str,
    judge_model: str,
) -> dict[str, Any]:
    """Compare reference-based judge verdicts against filled human_labels.json annotations."""
    if not human_labels_path.exists():
        return {
            "status": "skipped_missing_human_labels_file",
            "human_labels_path": str(human_labels_path),
            "judge_model": judge_model,
            "total_template_items": 0,
            "num_labeled": 0,
            "percent_agreement": None,
            "cohens_kappa": None,
            "confusion_matrix": None,
        }

    raw = json.loads(human_labels_path.read_text(encoding="utf-8"))
    human_items: list[dict[str, Any]] = (
        raw.get("items", []) if isinstance(raw, dict) else list(raw)
    )
    labeled_items = [
        item
        for item in human_items
        if item.get("human_label") is not None
        and str(item["human_label"]).strip().lower() in VALID_JUDGE_VERDICTS
    ]
    if not labeled_items:
        return {
            "status": "pending_human_labels",
            "human_labels_path": str(human_labels_path),
            "judge_model": judge_model,
            "total_template_items": len(human_items),
            "num_labeled": 0,
            "percent_agreement": None,
            "cohens_kappa": None,
            "confusion_matrix": None,
        }

    if not ollama_available:
        return {
            "status": "skipped_ollama_unavailable",
            "human_labels_path": str(human_labels_path),
            "judge_model": judge_model,
            "total_template_items": len(human_items),
            "num_labeled": len(labeled_items),
            "percent_agreement": None,
            "cohens_kappa": None,
            "confusion_matrix": None,
        }

    judge_verdicts: dict[str, str] = {}
    judge_details: list[dict[str, Any]] = []
    for item in labeled_items:
        qid = str(item["id"])
        verdict = await judge_reference_based(
            str(item["question"]),
            str(item["expected_answer"]),
            str(item["generated_answer"]),
            judge_model=judge_model,
            ollama_url=ollama_url,
        )
        judge_verdicts[qid] = str(verdict["verdict"])
        judge_details.append(
            {
                "id": qid,
                "human_label": str(item["human_label"]).strip().lower(),
                "judge_verdict": verdict["verdict"],
                "reason": verdict.get("reason", ""),
            }
        )

    await _release_ollama_chat_model(ollama_url, judge_model)
    agreement = compute_judge_agreement(human_items, judge_verdicts)
    agreement["human_labels_path"] = str(human_labels_path)
    agreement["judge_model"] = judge_model
    agreement["items"] = judge_details
    return agreement


async def evaluate_rag(
    *,
    top_k: int,
    ollama_available: bool,
    ollama_url: str,
    answer_model: str,
    judge_model: str,
    answer_provider: str = "ollama",
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    available_models: list[str] | None = None,
    embedders: tuple[str, ...] = EMBEDDER_ORDER,
    faithfulness_samples: int | None = 20,
    max_context_chars: int | None = None,
    pdf_dir: Path = PDF_DIR,
    golden_path: Path = GOLDEN_QA_PATH,
) -> dict[str, Any]:
    """Run RAG evaluation, context/refusal checks, reference judge, and abstention suite."""
    pdf_paths = _ensure_sample_pdfs(pdf_dir)
    golden_items: list[dict[str, Any]] = json.loads(golden_path.read_text(encoding="utf-8"))
    answerable_items = [
        item for item in golden_items if item.get("difficulty", "easy") != "unanswerable"
    ]
    unanswerable_items = [
        item for item in golden_items if item.get("difficulty", "easy") == "unanswerable"
    ]
    models_list = available_models or []

    embedder_reports: dict[str, dict[str, Any]] = {}
    embedder_chunks: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for embedder_key in embedders:
        if embedder_key == "hash":
            rep, chunks_map = _evaluate_single_embedder(
                embedder_key="hash",
                embed_model="intellidesk_local_hash",
                ollama_url=ollama_url,
                pdf_paths=pdf_paths,
                golden_items=golden_items,
                top_k=top_k,
            )
            embedder_reports["hash"] = rep
            embedder_chunks["hash"] = chunks_map
        elif embedder_key == "ollama":
            if not ollama_available:
                embedder_reports["ollama"] = _build_skipped_embedder_report(
                    embedder_key="ollama",
                    model_label=embed_model,
                    status="skipped_ollama_unavailable",
                    num_pdfs=len(pdf_paths),
                    golden_items=golden_items,
                )
            elif not is_ollama_model_available(embed_model, models_list):
                embedder_reports["ollama"] = _build_skipped_embedder_report(
                    embedder_key="ollama",
                    model_label=embed_model,
                    status="skipped_embed_model_unavailable",
                    num_pdfs=len(pdf_paths),
                    golden_items=golden_items,
                )
            else:
                rep, chunks_map = _evaluate_single_embedder(
                    embedder_key="ollama",
                    embed_model=embed_model,
                    ollama_url=ollama_url,
                    pdf_paths=pdf_paths,
                    golden_items=golden_items,
                    top_k=top_k,
                )
                embedder_reports["ollama"] = rep
                embedder_chunks["ollama"] = chunks_map
                await _release_ollama_model(ollama_url, embed_model)
        else:
            raise ValueError(f"Unsupported embedder option: {embedder_key!r}")

    primary_key = (
        "ollama"
        if embedder_reports.get("ollama", {}).get("status") == "completed"
        else next(
            (k for k, v in embedder_reports.items() if v.get("status") == "completed"),
            embedders[0],
        )
    )
    primary_report = embedder_reports[primary_key]
    primary_chunks = embedder_chunks.get(primary_key, {})
    retrieval_ms_by_qid = primary_report.get("retrieval_ms_by_qid") or {}

    sampled_items = sample_balanced_questions(answerable_items, faithfulness_samples)
    rec_lookup = {rec["id"]: rec for rec in primary_report["questions"]}
    if primary_report.get("status") == "completed":
        faithfulness_summary = await _run_answer_and_judge_suite(
            sampled_items=sampled_items,
            rec_lookup=rec_lookup,
            primary_chunks=primary_chunks,
            top_k=top_k,
            answer_provider="ollama",
            answer_model=answer_model,
            judge_model=judge_model,
            ollama_url=ollama_url,
            ollama_available=ollama_available,
            primary_embedder=primary_key,
            max_context_chars=max_context_chars,
        )
        unanswerable_summary = await _run_unanswerable_abstention_suite(
            unanswerable_items=unanswerable_items,
            retrieval_ms_by_qid=retrieval_ms_by_qid,
            primary_chunks=primary_chunks,
            top_k=top_k,
            answer_provider="ollama",
            answer_model=answer_model,
            ollama_url=ollama_url,
            ollama_available=ollama_available,
            primary_embedder=primary_key,
            max_context_chars=max_context_chars,
        )
    else:
        faithfulness_summary = await _run_answer_and_judge_suite(
            sampled_items=sampled_items,
            rec_lookup={},
            primary_chunks={},
            top_k=top_k,
            answer_provider="ollama",
            answer_model=answer_model,
            judge_model=judge_model,
            ollama_url=ollama_url,
            ollama_available=False,
            primary_embedder=primary_key,
            max_context_chars=max_context_chars,
        )
        unanswerable_summary = await _run_unanswerable_abstention_suite(
            unanswerable_items=unanswerable_items,
            retrieval_ms_by_qid={},
            primary_chunks={},
            top_k=top_k,
            answer_provider="ollama",
            answer_model=answer_model,
            ollama_url=ollama_url,
            ollama_available=False,
            primary_embedder=primary_key,
            max_context_chars=max_context_chars,
        )

    answer_comparisons: dict[str, dict[str, Any]] = {"ollama": faithfulness_summary}
    if (
        answer_provider.strip().lower() == "anthropic"
        and primary_report.get("status") == "completed"
    ):
        anthropic_model = app_config.ANTHROPIC_ROUTER_MODEL
        answer_comparisons["anthropic"] = await _run_answer_and_judge_suite(
            sampled_items=sampled_items,
            rec_lookup=rec_lookup,
            primary_chunks=primary_chunks,
            top_k=top_k,
            answer_provider="anthropic",
            answer_model=anthropic_model,
            judge_model=judge_model,
            ollama_url=ollama_url,
            ollama_available=ollama_available,
            primary_embedder=primary_key,
            max_context_chars=max_context_chars,
        )

    return {
        "status": "completed" if ollama_available else "retrieval_only_ollama_unavailable",
        "num_pdfs": len(pdf_paths),
        "ingested_chunks": primary_report["ingested_chunks"],
        "num_questions": len(answerable_items),
        "num_unanswerable": len(unanswerable_items),
        "top_k": top_k,
        "primary_embedder": primary_key,
        "embedders": embedder_reports,
        "hit_at_k": primary_report["hit_at_k"],
        "retrieval_latency_ms": primary_report["retrieval_latency_ms"],
        "faithfulness": faithfulness_summary,
        "unanswerable": unanswerable_summary,
        "answer_comparisons": answer_comparisons,
        "end_to_end_latency_ms": faithfulness_summary["end_to_end_latency_ms"],
        "questions": primary_report["questions"],
    }


def _build_skipped_router_report(
    *,
    strategy: str,
    status: str,
    model_label: str,
    num_queries: int,
    error: str | None = None,
) -> dict[str, Any]:
    rep: dict[str, Any] = {
        "strategy": strategy,
        "status": status,
        "model": model_label,
        "num_queries": num_queries,
        "correct": None,
        "accuracy": None,
        "accuracy_ci95": None,
        "per_class": None,
        "labels": list(VALID_ROUTES),
        "confusion_matrix": None,
        "warm_latency_ms": {"n": 0, "p50": None, "p95": None},
        "cold_swap_latency_ms": {"n": 0, "p50": None, "p95": None},
        "latency_ms": {"p50": None, "p95": None},
        "predictions": [],
    }
    if error:
        rep["error"] = error
    return rep


def _sample_cold_swap_items(
    items: list[dict[str, str]],
    max_samples: int,
) -> list[dict[str, str]]:
    if max_samples <= 0 or not items:
        return []
    if max_samples >= len(items):
        return list(items)
    return [items[(i * len(items)) // max_samples] for i in range(max_samples)]


async def _evaluate_single_router(
    *,
    strategy: str,
    items: list[dict[str, str]],
    train_items: list[dict[str, str]],
    ollama_url: str,
    router_model: str,
    embed_model: str,
    knn_index: EmbeddingRouterIndex | None,
    cold_swap_samples: int = 5,
) -> dict[str, Any]:
    """Run warm accuracy/latency (all queries) plus cold-swap latency (`keep_alive=0`)."""
    model_label = embed_model if strategy == "embedding_knn" else (
        f"{router_model}+{embed_model}" if strategy == "hybrid" else router_model
    )

    if strategy in {"baseline", "few_shot"}:
        await _warmup_ollama_chat_model(ollama_url, router_model)

    predictions: list[dict[str, Any]] = []
    warm_latencies_ms: list[float] = []
    correct = 0
    decision_sources: dict[str, int] = {}

    for item in items:
        t0 = time.perf_counter()
        try:
            res = await classify_query_with_usage(
                item["query"],
                base_url=ollama_url,
                model=router_model,
                strategy=strategy,
                train_items=train_items,
                knn_index=knn_index,
                embed_model=embed_model,
                unload_between_stages=True,
            )
        except (HTTPException, httpx.HTTPError, ValueError, RuntimeError) as exc:
            err_msg = str(exc.detail if isinstance(exc, HTTPException) else exc)
            return _build_skipped_router_report(
                strategy=strategy,
                status="failed_ollama_error",
                model_label=model_label,
                num_queries=len(items),
                error=err_msg,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        warm_latencies_ms.append(elapsed_ms)
        predicted = str(res["route"])
        source = str(res.get("decision_source", strategy))
        decision_sources[source] = decision_sources.get(source, 0) + 1
        is_correct = predicted == item["expected_route"]
        if is_correct:
            correct += 1
        predictions.append(
            {
                "id": item["id"],
                "expected_route": item["expected_route"],
                "predicted_route": predicted,
                "decision_source": source,
                "correct": is_correct,
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    cold_items = _sample_cold_swap_items(items, cold_swap_samples)
    cold_latencies_ms: list[float] = []
    for item in cold_items:
        await _release_ollama_chat_model(ollama_url, router_model)
        await _release_ollama_model(ollama_url, embed_model)
        t0 = time.perf_counter()
        try:
            await classify_query_with_usage(
                item["query"],
                base_url=ollama_url,
                model=router_model,
                strategy=strategy,
                train_items=train_items,
                knn_index=knn_index,
                embed_model=embed_model,
                keep_alive=0,
                unload_between_stages=True,
            )
        except (HTTPException, httpx.HTTPError, ValueError, RuntimeError):
            break
        cold_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    matrix = build_confusion_matrix(predictions, VALID_ROUTES)
    per_class: dict[str, dict[str, Any]] = {}
    for route in VALID_ROUTES:
        route_total = sum(matrix[route].values())
        route_correct = matrix[route][route]
        ci = wilson_interval(route_correct, route_total)
        per_class[route] = {
            "correct": route_correct,
            "total": route_total,
            "accuracy": round(route_correct / route_total, 4) if route_total else 0.0,
            "ci95": [ci[0], ci[1]],
        }

    acc_ci = wilson_interval(correct, len(items))
    warm_summary = summarize_latencies(warm_latencies_ms)
    cold_summary = summarize_latencies(cold_latencies_ms)

    return {
        "strategy": strategy,
        "status": "completed",
        "model": model_label,
        "num_queries": len(items),
        "correct": correct,
        "accuracy": round(correct / len(items), 4) if items else 0.0,
        "accuracy_ci95": [acc_ci[0], acc_ci[1]],
        "per_class": per_class,
        "decision_sources": decision_sources,
        "labels": list(VALID_ROUTES),
        "confusion_matrix": matrix,
        "warm_latency_ms": warm_summary,
        "cold_swap_latency_ms": cold_summary,
        "latency_ms": {
            "p50": warm_summary["p50"],
            "p95": warm_summary["p95"],
        },
        "predictions": predictions,
    }


async def evaluate_routers(
    *,
    ollama_available: bool,
    ollama_url: str,
    router_model: str,
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    available_models: list[str] | None = None,
    strategies: tuple[str, ...] = VALID_STRATEGIES,
    queries_path: Path = ROUTER_QUERIES_PATH,
    train_path: Path = ROUTER_TRAIN_PATH,
    cold_swap_samples: int = 5,
) -> dict[str, dict[str, Any]]:
    """Evaluate baseline, few_shot, embedding_knn, and hybrid routers on held-out queries."""
    items: list[dict[str, str]] = json.loads(queries_path.read_text(encoding="utf-8"))
    train_items = load_router_train_examples(train_path)
    models_list = available_models or []
    embed_ok = ollama_available and is_ollama_model_available(embed_model, models_list)

    results: dict[str, dict[str, Any]] = {}
    knn_index: EmbeddingRouterIndex | None = None

    # Build shared kNN index once from router_train.json if embedding strategies are requested.
    if embed_ok and any(s in {"embedding_knn", "hybrid"} for s in strategies):
        try:
            knn_index = await EmbeddingRouterIndex.build(
                base_url=ollama_url,
                embed_model=embed_model,
                train_items=train_items,
            )
        except (httpx.HTTPError, RuntimeError, ValueError):
            knn_index = None

    # Run embedding_knn before LLM strategies and unload embed model to keep 4GB VRAM clean.
    ordered = [s for s in ("embedding_knn", "baseline", "few_shot", "hybrid") if s in strategies]
    for strategy in ordered:
        if not ollama_available:
            results[strategy] = _build_skipped_router_report(
                strategy=strategy,
                status="skipped_ollama_unavailable",
                model_label=embed_model if strategy == "embedding_knn" else router_model,
                num_queries=len(items),
            )
            continue
        if strategy == "embedding_knn" and not embed_ok:
            results[strategy] = _build_skipped_router_report(
                strategy=strategy,
                status="skipped_embed_model_unavailable",
                model_label=embed_model,
                num_queries=len(items),
            )
            continue
        if strategy == "embedding_knn" and knn_index is None:
            results[strategy] = _build_skipped_router_report(
                strategy=strategy,
                status="failed_ollama_error",
                model_label=embed_model,
                num_queries=len(items),
            )
            continue

        rep = await _evaluate_single_router(
            strategy=strategy,
            items=items,
            train_items=train_items,
            ollama_url=ollama_url,
            router_model=router_model,
            embed_model=embed_model,
            knn_index=knn_index,
            cold_swap_samples=cold_swap_samples,
        )
        results[strategy] = rep
        if strategy == "embedding_knn":
            await _release_ollama_model(ollama_url, embed_model)
        elif strategy in {"baseline", "few_shot", "hybrid"}:
            await _release_ollama_chat_model(ollama_url, router_model)
            await _release_ollama_model(ollama_url, embed_model)

    return {s: results[s] for s in strategies if s in results}


async def evaluate_router(
    *,
    ollama_available: bool,
    ollama_url: str,
    router_model: str,
    queries_path: Path = ROUTER_QUERIES_PATH,
) -> dict[str, Any]:
    """Evaluate baseline router accuracy and 4x4 confusion matrix."""
    suite = await evaluate_routers(
        ollama_available=ollama_available,
        ollama_url=ollama_url,
        router_model=router_model,
        strategies=("baseline",),
        queries_path=queries_path,
    )
    return suite["baseline"]


def _format_ci(ci: list[float] | None) -> str:
    if not ci or len(ci) != 2:
        return ""
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _format_hit_cell(
    split_data: dict[str, Any], k_key: str, metric_prefix: str, status: str
) -> str:
    hit_at_k = split_data.get("hit_at_k")
    if hit_at_k is None:
        return f"N/A ({status})"
    bucket = hit_at_k[k_key]
    total = split_data["num_questions"]
    rate = bucket[f"{metric_prefix}_hit_rate"]
    hits = bucket[f"{metric_prefix}_hits"]
    ci = bucket.get(f"{metric_prefix}_hit_ci95")
    ci_str = f" {_format_ci(ci)}" if ci else ""
    return f"{rate:.4f}{ci_str} ({hits}/{total})"


def _format_latency_cell(
    split_data: dict[str, Any], status: str, *, embedder_key: str = "hash"
) -> str:
    lat = split_data.get("retrieval_latency_ms") or {}
    if lat.get("p50") is None:
        return f"N/A ({status})"
    outlier_note = ""
    if lat.get("outlier_count"):
        outlier_note = f" [{lat['outlier_count']} outlier >60s excluded]"
    if lat.get("p95") is None:
        base = f"median {lat['p50']:.2f} ms (n={lat.get('n_used', split_data['num_questions'])})"
    else:
        base = f"{lat['p50']:.2f} ms / {lat['p95']:.2f} ms"
    note = (
        " (includes model load/unload; not representative of a warm service)"
        if embedder_key == "ollama"
        else ""
    )
    return f"{base}{outlier_note}{note}"


def _format_router_latency_pair(lat: dict[str, Any] | None, status: str) -> str:
    if not lat or lat.get("p50") is None:
        return f"N/A ({status})"
    n_used = lat.get("n_used", lat.get("n", 0))
    outlier_note = ""
    if lat.get("outlier_count"):
        outlier_note = f"; {lat['outlier_count']} outlier >60s excluded"
    if lat.get("p95") is None:
        return f"median {lat['p50']:.1f} ms (n={n_used}{outlier_note})"
    return f"{lat['p50']:.1f} / {lat['p95']:.1f} ms (n={n_used}{outlier_note})"


def _collect_outlier_notes(report: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    rag = report["rag"]
    for embed_key, embed_rep in rag["embedders"].items():
        for split_name in ("easy", "hard"):
            lat = (embed_rep["splits"][split_name] or {}).get("retrieval_latency_ms") or {}
            if lat.get("outlier_count"):
                vals = ", ".join(f"{v:.1f} ms" for v in lat["outliers_ms"])
                notes.append(f"`{embed_key}` retrieval (`{split_name}`): excluded {vals}")
    e2e_lat = rag.get("end_to_end_latency_ms") or {}
    if e2e_lat.get("outlier_count"):
        vals = ", ".join(f"{v:.1f} ms" for v in e2e_lat["outliers_ms"])
        notes.append(f"RAG E2E latency: excluded {vals}")
    for strat_key, r_rep in (report.get("routers") or {}).items():
        for label, field in (("warm", "warm_latency_ms"), ("cold-swap", "cold_swap_latency_ms")):
            lat = r_rep.get(field) or {}
            if lat.get("outlier_count"):
                vals = ", ".join(f"{v:.1f} ms" for v in lat["outliers_ms"])
                notes.append(f"Router `{strat_key}` ({label}): excluded {vals}")
    return notes


def _format_rate_count(
    rate: float | None,
    count: int | None,
    denom: int | None,
    ci: list[float] | None,
    status: str,
) -> str:
    if rate is None or count is None or not denom:
        return f"N/A ({status})"
    ci_str = f" {_format_ci(ci)}" if ci else ""
    return f"{rate:.4f}{ci_str} ({count}/{denom})"


def _format_comparison_row(comp: dict[str, Any]) -> str:
    status = comp["status"]
    label = f"`{comp['answer_model']}` (`{comp['answer_provider']}`)"
    judge_label = f"`{comp['judge_model']}`"
    n_str = f"{comp['sample_size']} ({comp['easy_samples']} easy / {comp['hard_samples']} hard)"
    completed = comp["completed_samples"]
    if completed == 0:
        na = f"N/A ({status})"
        return " | ".join([f"| {label}", judge_label, n_str, *([na] * 10)]) + " |"

    headline_str = _format_rate_count(
        comp.get("headline_accuracy"),
        comp.get("headline_correct_count"),
        completed,
        comp.get("headline_accuracy_ci95"),
        status,
    )
    non_ref_n = comp.get("non_refusal_count") or 0
    non_ref_acc = comp.get("non_refusal_accuracy")
    non_ref_c = comp.get("non_refusal_correct_count")
    non_ref_str = (
        f"{non_ref_acc:.4f} ({non_ref_c}/{non_ref_n})"
        if non_ref_acc is not None and non_ref_n
        else "N/A (n=0)"
    )
    refusal_str = _format_rate_count(
        comp.get("refusal_rate"),
        comp.get("refusal_count"),
        completed,
        comp.get("refusal_ci95"),
        status,
    )
    ctx_count = comp.get("answer_in_context_count")
    ctx_str = _format_rate_count(
        comp.get("answer_in_context_rate"),
        ctx_count,
        completed,
        comp.get("answer_in_context_ci95"),
        status,
    )
    ref_in_ctx_rate = comp.get("refusal_when_answer_in_context_rate")
    ref_in_ctx_cnt = comp.get("refusal_when_answer_in_context_count")
    ref_in_ctx_str = (
        f"{ref_in_ctx_rate:.4f} ({ref_in_ctx_cnt}/{ctx_count})"
        if ref_in_ctx_rate is not None and ctx_count
        else "N/A (0 in-ctx)"
    )
    vc = comp.get("judge_verdict_counts")
    verdicts_str = (
        f"{vc['correct']}/{vc['incorrect']}/{vc['refusal']}"
        if vc
        else f"N/A ({status})"
    )
    curated_recall_str = (
        f"{comp['mean_fact_match']:.4f}"
        if comp["mean_fact_match"] is not None
        else f"N/A ({status})"
    )
    all_curated_str = _format_rate_count(
        comp.get("fact_pass_rate"),
        comp.get("fact_pass_count"),
        completed,
        comp.get("fact_pass_ci95"),
        status,
    )
    legacy_recall_str = (
        f"{comp['legacy_fact_recall']:.4f}"
        if comp.get("legacy_fact_recall") is not None
        else f"N/A ({status})"
    )
    e2e_str = _format_router_latency_pair(comp.get("end_to_end_latency_ms") or {}, status)
    return (
        f"| {label} | {judge_label} | {n_str} | {headline_str} | {non_ref_str} | "
        f"{refusal_str} | {ctx_str} | {ref_in_ctx_str} | {verdicts_str} | "
        f"{curated_recall_str} | {all_curated_str} | {legacy_recall_str} | {e2e_str} |"
    )


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Format the evaluation report into Markdown summary and comparison tables."""
    rag = report["rag"]
    routers: dict[str, dict[str, Any]] = report.get("routers") or {"baseline": report["router"]}
    comparisons: dict[str, dict[str, Any]] = rag.get("answer_comparisons") or {
        "ollama": rag["faithfulness"]
    }
    answer_models_desc = ", ".join(
        f"`{comp['answer_model']}` (`{comp['answer_provider']}`)"
        for comp in comparisons.values()
    )
    judge_model_name = rag["faithfulness"]["judge_model"]

    lines = [
        f"# IntelliDesk Evaluation Report ({report['timestamp']})",
        "",
        f"- **Ollama URL:** `{report['ollama_url']}` (reachable: `{report['ollama_available']}`)",
        f"- **Embed Model (Ollama):** `{report.get('embed_model', DEFAULT_OLLAMA_EMBED_MODEL)}`",
        f"- **Answer Model(s):** {answer_models_desc}",
        f"- **Judge Model (Reference-Based, Separate):** `{judge_model_name}`",
        f"- **Router LLM Model:** `{report['router']['model']}`",
        f"- **Corpus:** `{rag['num_pdfs']}` PDFs, `{rag['num_questions']}` answerable + "
        f"`{rag.get('num_unanswerable', 0)}` unanswerable questions",
        "",
        "## RAG Retrieval Comparison (Easy vs Hard)",
        "",
        "| Embedder | Model | Split | Questions | `doc_hit@1` (95% CI) | "
        "`page_hit@1` (95% CI) | `doc_hit@5` (95% CI) | `page_hit@5` (95% CI) | "
        "Retrieval `p50` / `p95` |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for embedder_key, embed_rep in rag["embedders"].items():
        status = embed_rep["status"]
        model_label = embed_rep["embed_model"]
        for split_name in ("easy", "hard"):
            split_data = embed_rep["splits"][split_name]
            lines.append(
                f"| `{embedder_key}` | `{model_label}` | `{split_name}` | "
                f"{split_data['num_questions']} | "
                f"{_format_hit_cell(split_data, '@1', 'doc', status)} | "
                f"{_format_hit_cell(split_data, '@1', 'page', status)} | "
                f"{_format_hit_cell(split_data, '@5', 'doc', status)} | "
                f"{_format_hit_cell(split_data, '@5', 'page', status)} | "
                f"{_format_latency_cell(split_data, status, embedder_key=embedder_key)} |"
            )

    lines.extend(
        [
            "",
            "_Note: `ollama` (`nomic-embed-text`) retrieval latency includes model load/unload; "
            "not representative of a warm service._",
            "",
            f"## RAG Generation & Fact-Check Summary "
            f"(Answer: {answer_models_desc} | Judge: `{judge_model_name}`)",
            "",
            "| Answer Model (Provider) | Judge Model | Sampled Qs | "
            "Headline Accuracy (`correct` / All) | Non-Refusal Accuracy (`N`) | "
            "Refusal Rate | Answer-in-Context Rate | Refusal-When-In-Context | "
            "Verdicts (`C`/`I`/`R`) | Curated Fact Recall | "
            "Curated All-Facts (95% CI) | Legacy Fact Recall | E2E Latency |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for comp in comparisons.values():
        lines.append(_format_comparison_row(comp))

    unans = rag.get("unanswerable") or {}
    lines.extend(
        [
            "",
            "## Unanswerable Question Abstention Summary (Separate from Answerable)",
            "",
            "| Answer Model (Provider) | Unanswerable Qs | Abstention Accuracy (95% CI) | "
            "Hallucinated | E2E Latency |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    if unans:
        u_status = unans["status"]
        u_label = f"`{unans['answer_model']}` (`{unans['answer_provider']}`)"
        u_total = unans["total_unanswerable"]
        if unans.get("completed_samples"):
            u_acc = _format_rate_count(
                unans.get("abstention_accuracy"),
                unans.get("abstained_count"),
                unans["completed_samples"],
                unans.get("abstention_ci95"),
                u_status,
            )
            u_hal = str(unans.get("hallucinated_count"))
            u_lat = _format_router_latency_pair(
                unans.get("end_to_end_latency_ms") or {}, u_status
            )
        else:
            na = f"N/A ({u_status})"
            u_acc, u_hal, u_lat = na, na, na
        lines.append(f"| {u_label} | {u_total} | {u_acc} | {u_hal} | {u_lat} |")

    agreement = report.get("judge_agreement")
    if agreement is not None:
        lines.extend(
            [
                "",
                "## Reference Judge Agreement vs Human Labels",
                "",
                f"- **Status:** `{agreement['status']}` "
                f"(labeled: `{agreement.get('num_labeled', 0)}` / "
                f"`{agreement.get('total_template_items', 0)}`)",
            ]
        )
        if agreement.get("status") == "completed":
            lines.extend(
                [
                    f"- **Judge Model:** `{agreement.get('judge_model')}`",
                    f"- **Percent Agreement:** `{agreement['percent_agreement']:.4f}` "
                    f"({agreement.get('exact_matches')}/{agreement.get('num_labeled')})",
                    f"- **Cohen's Kappa:** `{agreement['cohens_kappa']:.4f}`",
                ]
            )
            cm = agreement.get("confusion_matrix")
            if cm:
                lines.extend(["", "| Human \\ Judge | " + " | ".join(VALID_JUDGE_VERDICTS) + " |"])
                lines.append("|---|" + "|".join(["---:"] * len(VALID_JUDGE_VERDICTS)) + "|")
                for h_lab in VALID_JUDGE_VERDICTS:
                    row_vals = " | ".join(str(cm[h_lab][j_lab]) for j_lab in VALID_JUDGE_VERDICTS)
                    lines.append(f"| `{h_lab}` | {row_vals} |")

    lines.extend(
        [
            "",
            "## Router Comparison (Held-Out 40 Queries)",
            "",
            "| Router | Accuracy (95% Wilson CI) | Warm `p50` / `p95` | "
            "Cold-Swap Median (`n < 20`, `keep_alive=0`) | `pdf_qa` | `code_review` | "
            "`data_analysis` | `debate` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for strat_key, r_rep in routers.items():
        r_status = r_rep["status"]
        if r_rep["accuracy"] is not None:
            acc_str = (
                f"{r_rep['accuracy']:.4f} {_format_ci(r_rep.get('accuracy_ci95'))} "
                f"({r_rep['correct']}/{r_rep['num_queries']})"
            )
            per_class = r_rep.get("per_class") or {}
            cls_cells = " | ".join(
                f"{per_class[c]['correct']}/{per_class[c]['total']}" for c in VALID_ROUTES
            )
        else:
            acc_str = f"N/A ({r_status})"
            cls_cells = " | ".join(f"N/A ({r_status})" for _ in VALID_ROUTES)

        warm_str = _format_router_latency_pair(r_rep.get("warm_latency_ms"), r_status)
        cold_str = _format_router_latency_pair(r_rep.get("cold_swap_latency_ms"), r_status)
        lines.append(
            f"| `{strat_key}` | {acc_str} | {warm_str} | {cold_str} | {cls_cells} |"
        )

    outlier_notes = _collect_outlier_notes(report)
    if outlier_notes:
        lines.extend(["", "**Outlier Notice (`> 60 s` samples excluded from percentiles):**"])
        for note in outlier_notes:
            lines.append(f"- {note}")

    lines.extend(["", "## Router Confusion Matrices (Rows = Expected, Cols = Predicted)", ""])
    for strat_key, r_rep in routers.items():
        lines.append(f"### `{strat_key}`")
        lines.append("")
        if r_rep["confusion_matrix"] is None:
            lines.append(f"_Skipped: `{r_rep['status']}`._")
        else:
            labels = r_rep["labels"]
            header = "| Expected \\ Predicted | " + " | ".join(labels) + " |"
            sep = "|---|" + "|".join(["---:"] * len(labels)) + "|"
            lines.extend([header, sep])
            for exp in labels:
                counts = " | ".join(str(r_rep["confusion_matrix"][exp][pred]) for pred in labels)
                lines.append(f"| `{exp}` | {counts} |")
        lines.append("")

    return "\n".join(lines)


def render_error_analysis_markdown(report: dict[str, Any]) -> str:
    """Render per-question failure analysis split by context-contains-facts vs generation."""
    faith = report["rag"]["faithfulness"]
    questions = faith.get("questions") or []
    counts = faith.get("failure_group_counts") or {
        "answer_not_in_context": 0,
        "answer_in_context_generation_fail": 0,
        "passed": 0,
    }
    total = len(questions)

    embed_label = report.get("embed_model", DEFAULT_OLLAMA_EMBED_MODEL)
    ans_prov = faith.get("answer_provider", "ollama")

    def _group_row(label: str, count: int) -> str:
        share = f"{(count / total):.4f}" if total else "N/A"
        return f"| {label} | {count} | {share} |"

    in_ctx_rate = faith.get("answer_in_context_rate")
    ref_rate = faith.get("refusal_rate")
    ref_in_ctx_rate = faith.get("refusal_when_answer_in_context_rate")
    headline_acc = faith.get("headline_accuracy")
    non_ref_acc = faith.get("non_refusal_accuracy")

    lines = [
        f"# IntelliDesk Error Analysis ({report['timestamp']})",
        "",
        f"- **Embedder:** `{faith['embedder']}` (`{embed_label}`)",
        f"- **Answer Model:** `{faith['answer_model']}` (`{ans_prov}`)",
        f"- **Judge Model:** `{faith['judge_model']}`",
        f"- **Sampled Questions:** `{faith['sample_size']}` (completed: `{total}`)",
        f"- **Status:** `{faith['status']}`",
        f"- **Headline Accuracy (`correct` / All):** "
        f"`{f'{headline_acc:.4f}' if headline_acc is not None else 'N/A'}`",
        f"- **Non-Refusal Accuracy (`N={faith.get('non_refusal_count', 0)}`):** "
        f"`{f'{non_ref_acc:.4f}' if non_ref_acc is not None else 'N/A'}`",
        f"- **Answer-in-Context Rate:** "
        f"`{f'{in_ctx_rate:.4f}' if in_ctx_rate is not None else 'N/A'}` "
        f"({faith.get('answer_in_context_count')}/{total})",
        f"- **Refusal Rate:** "
        f"`{f'{ref_rate:.4f}' if ref_rate is not None else 'N/A'}` "
        f"({faith.get('refusal_count')}/{total})",
        f"- **Refusal-When-Answer-in-Context Rate:** "
        f"`{f'{ref_in_ctx_rate:.4f}' if ref_in_ctx_rate is not None else 'N/A'}` "
        f"({faith.get('refusal_when_answer_in_context_count')}/"
        f"{faith.get('answer_in_context_count')})",
        "",
        "## Failure Group Counts",
        "",
        "| Group | Count | Share |",
        "|---|---:|---:|",
        _group_row(
            "(i) Answer not in context (retrieval/chunking)",
            counts["answer_not_in_context"],
        ),
        _group_row(
            "(ii) Answer in context, generation failed (refusal/incorrect)",
            counts["answer_in_context_generation_fail"],
        ),
        _group_row(
            "Passed (answer in context, all curated facts, judge `correct`)",
            counts["passed"],
        ),
        "",
    ]

    group_specs = (
        ("answer_not_in_context", "## (i) Answer Not in Context (Retrieval/Chunking)"),
        (
            "answer_in_context_generation_fail",
            "## (ii) Answer in Context but Failed (Generation / Refusal)",
        ),
        ("passed", "## Passed"),
    )
    for group_key, heading in group_specs:
        lines.extend([heading, ""])
        bucket = [q for q in questions if q.get("failure_group") == group_key]
        if not bucket:
            lines.extend(["_None._", ""])
            continue
        for rec in bucket:
            fc = rec["fact_check"]
            cc = rec["context_check"]
            legacy = rec["legacy_fact_check"]
            judge = rec["faithfulness"]
            header_loc = f"{rec['difficulty']}, `{rec['pdf']}` p.{rec['source_page']}"
            lines.extend(
                [
                    f"### `{rec['id']}` ({header_loc})",
                    "",
                    f"- **Question:** {rec['question']}",
                    f"- **Expected Answer:** {rec['expected_answer']}",
                    f"- **Required Facts:** `{fc['required_facts']}`",
                    f"- **Context Contains Facts (`all={cc['all_facts_in_context']}`):** "
                    f"in=`{cc['facts_in_context']}` | missing=`{cc['facts_missing_from_context']}`",
                    f"- **Generated Answer:** {rec['generated_answer']}",
                    f"- **Refusal Detected:** `{rec['is_refusal']}` "
                    f"(pattern: `{rec['refusal_check'].get('matched_pattern')}`)",
                    f"- **Curated Facts:** matched=`{fc['matched_facts']}` | "
                    f"missing=`{fc['missing_facts']}` (score `{fc['fact_match_score']}`)",
                    f"- **Legacy Fact Recall:** `{legacy['fact_match_score']}` "
                    f"(missing=`{legacy['missing_facts']}`)",
                    f"- **Reference Judge:** verdict=`{judge.get('verdict')}` "
                    f"(score=`{judge.get('score')}`) — {judge.get('reason', '')}",
                    "- **Retrieved Top-5:**",
                ]
            )
            for chunk in rec["retrieved_top_5"]:
                hit_label = "HIT" if chunk["hit"] else "miss"
                lines.append(
                    f"  - `#{chunk['rank']}` `{chunk['source']}` p.`{chunk['page']}` [{hit_label}]"
                )
            lines.append("")

    return "\n".join(lines)


def _resolve_embedders(choice: str) -> tuple[str, ...]:
    normalized = choice.strip().lower()
    if normalized == "both":
        return EMBEDDER_ORDER
    if normalized in {"hash", "ollama"}:
        return (normalized,)
    raise ValueError(f"Unsupported --embedder choice: {choice!r}")


async def run_eval(
    *,
    top_k: int = RETRIEVAL_TOP_K,
    ollama_url: str = OLLAMA_BASE_URL,
    judge_model: str | None = None,
    answer_model: str | None = None,
    answer_provider: str = "ollama",
    router_model: str | None = None,
    embed_model: str | None = None,
    embedder: str = "both",
    faithfulness_samples: int | None = 20,
    max_context_chars: int | None = None,
    cold_swap_samples: int = 5,
    router_strategies: tuple[str, ...] = VALID_STRATEGIES,
    human_labels_path: Path = HUMAN_LABELS_PATH,
    error_analysis: bool = False,
    skip_llm: bool = False,
    results_dir: Path = RESULTS_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    """Run the full evaluation suite and persist JSON + Markdown outputs."""
    resolved_judge = (
        judge_model or os.getenv("EVAL_JUDGE_MODEL") or EVAL_JUDGE_MODEL or OLLAMA_MODEL
    )
    resolved_answer = (
        answer_model or os.getenv("EVAL_ANSWER_MODEL") or EVAL_ANSWER_MODEL or OLLAMA_MODEL
    )
    resolved_router = (
        router_model or os.getenv("EVAL_ROUTER_MODEL") or EVAL_ROUTER_MODEL or OLLAMA_ROUTER_MODEL
    )
    resolved_embed = (
        embed_model or os.getenv("EVAL_EMBED_MODEL") or DEFAULT_OLLAMA_EMBED_MODEL
    )
    selected_embedders = _resolve_embedders(embedder)

    if skip_llm:
        ollama_available = False
        available_models: list[str] = []
    else:
        ollama_available, available_models = await check_ollama_available(ollama_url)

    rag_report = await evaluate_rag(
        top_k=top_k,
        ollama_available=ollama_available,
        ollama_url=ollama_url,
        answer_model=resolved_answer,
        judge_model=resolved_judge,
        answer_provider=answer_provider,
        embed_model=resolved_embed,
        available_models=available_models,
        embedders=selected_embedders,
        faithfulness_samples=faithfulness_samples,
        max_context_chars=max_context_chars,
    )
    judge_agreement_report = await evaluate_judge_agreement(
        human_labels_path=human_labels_path,
        ollama_available=ollama_available,
        ollama_url=ollama_url,
        judge_model=resolved_judge,
    )
    router_reports = await evaluate_routers(
        ollama_available=ollama_available,
        ollama_url=ollama_url,
        router_model=resolved_router,
        embed_model=resolved_embed,
        available_models=available_models,
        strategies=router_strategies,
        cold_swap_samples=cold_swap_samples,
    )
    primary_router = router_reports.get("baseline") or next(iter(router_reports.values()))

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report: dict[str, Any] = {
        "timestamp": timestamp,
        "ollama_url": ollama_url,
        "ollama_available": ollama_available,
        "available_models": available_models,
        "embed_model": resolved_embed,
        "hybrid_params": {
            "k": HYBRID_KNN_K,
            "top_sim": 0.55,
            "margin": 0.20,
            "calibrated_on": "router_train.json (LOOCV)",
        },
        "rag": rag_report,
        "judge_agreement": judge_agreement_report,
        "router": primary_router,
        "routers": router_reports,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{timestamp}.json"
    md_path = results_dir / f"{timestamp}.md"

    if error_analysis:
        ea_path = results_dir / f"error_analysis_{timestamp}.md"
        report["error_analysis_path"] = str(ea_path)
        ea_path.write_text(render_error_analysis_markdown(report), encoding="utf-8")

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = render_markdown_summary(report)
    md_path.write_text(markdown, encoding="utf-8")
    return report, json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IntelliDesk RAG and router evaluations.")
    parser.add_argument("--k", type=int, default=RETRIEVAL_TOP_K, help="Top-k for hit@k.")
    parser.add_argument("--ollama-url", default=OLLAMA_BASE_URL, help="Ollama base URL.")
    parser.add_argument("--judge-model", default=None, help="Judge model for evaluation.")
    parser.add_argument("--answer-model", default=None, help="Answer model for RAG generation.")
    parser.add_argument(
        "--answer-provider",
        choices=("ollama", "anthropic"),
        default="ollama",
        help="Optional comparison provider ('anthropic' reruns sampled Qs with claude-haiku).",
    )
    parser.add_argument("--router-model", default=None, help="Model for router classification.")
    parser.add_argument(
        "--embed-model",
        default=None,
        help="Ollama embedding model (defaults to nomic-embed-text).",
    )
    parser.add_argument(
        "--embedder",
        choices=("both", "hash", "ollama"),
        default="both",
        help="Which embedding backend(s) to evaluate.",
    )
    parser.add_argument(
        "--faithfulness-samples",
        type=int,
        default=20,
        help="Balanced easy/hard sample count for faithfulness and E2E latency (default: 20).",
    )
    parser.add_argument(
        "--cold-swap-samples",
        type=int,
        default=5,
        help="Sample count for keep_alive=0 cold-swap router latency (default: 5).",
    )
    parser.add_argument(
        "--human-labels",
        type=Path,
        default=HUMAN_LABELS_PATH,
        help="Path to human_labels.json for judge agreement evaluation.",
    )
    parser.add_argument(
        "--error-analysis",
        action="store_true",
        help="Write error_analysis_<timestamp>.md for sampled questions.",
    )
    parser.add_argument("--skip-llm", action="store_true", help="Skip Ollama-backed eval steps.")
    args = parser.parse_args()

    report, json_path, md_path = asyncio.run(
        run_eval(
            top_k=args.k,
            ollama_url=args.ollama_url,
            judge_model=args.judge_model,
            answer_model=args.answer_model,
            answer_provider=args.answer_provider,
            router_model=args.router_model,
            embed_model=args.embed_model,
            embedder=args.embedder,
            faithfulness_samples=args.faithfulness_samples,
            cold_swap_samples=args.cold_swap_samples,
            human_labels_path=args.human_labels,
            error_analysis=args.error_analysis,
            skip_llm=args.skip_llm,
        )
    )
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved JSON: {json_path}")
    print(f"Saved Markdown: {md_path}")
    if report.get("error_analysis_path"):
        print(f"Saved Error Analysis: {report['error_analysis_path']}")


if __name__ == "__main__":
    main()
