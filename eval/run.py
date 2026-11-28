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

from backend.agents.router import VALID_ROUTES, classify_query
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
    build_confusion_matrix,
    compute_hit_at_k,
    generate_grounded_answer,
    judge_faithfulness,
    percentile,
    sample_balanced_questions,
    summarize_retrieval_hits,
)

EVAL_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = EVAL_DIR / "fixtures"
PDF_DIR = FIXTURES_DIR / "pdfs"
GOLDEN_QA_PATH = FIXTURES_DIR / "golden_qa.json"
ROUTER_QUERIES_PATH = FIXTURES_DIR / "router_queries.json"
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
    """Best-effort unload of an Ollama model (`keep_alive=0`) to free GPU VRAM."""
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


def _build_skipped_embedder_report(
    *,
    embedder_key: str,
    model_label: str,
    status: str,
    num_pdfs: int,
    golden_items: list[dict[str, Any]],
    error: str | None = None,
) -> dict[str, Any]:
    easy_count = sum(1 for item in golden_items if item.get("difficulty", "easy") == "easy")
    hard_count = sum(1 for item in golden_items if item.get("difficulty", "easy") == "hard")
    total = len(golden_items)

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
    """Run ingestion and top-k retrieval for one embedder across all golden questions."""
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
            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            chunks_by_qid[item["id"]] = chunks

            record: dict[str, Any] = {
                "id": item["id"],
                "pdf": item["pdf"],
                "source_page": item["source_page"],
                "difficulty": item.get("difficulty", "easy"),
                "retrieval_ms": round(retrieval_ms, 3),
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
    }
    return report, chunks_by_qid


async def evaluate_rag(
    *,
    top_k: int,
    ollama_available: bool,
    ollama_url: str,
    answer_model: str,
    judge_model: str,
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    available_models: list[str] | None = None,
    embedders: tuple[str, ...] = EMBEDDER_ORDER,
    faithfulness_samples: int | None = 20,
    pdf_dir: Path = PDF_DIR,
    golden_path: Path = GOLDEN_QA_PATH,
) -> dict[str, Any]:
    """Run RAG evaluation for hash and Ollama semantic embedders plus optional faithfulness."""
    pdf_paths = _ensure_sample_pdfs(pdf_dir)
    golden_items: list[dict[str, Any]] = json.loads(golden_path.read_text(encoding="utf-8"))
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

    e2e_latencies_ms: list[float] = []
    faithfulness_scores: list[float] = []
    faithfulness_records: list[dict[str, Any]] = []
    sampled_items = sample_balanced_questions(golden_items, faithfulness_samples)
    sampled_easy = sum(1 for item in sampled_items if item.get("difficulty", "easy") == "easy")
    sampled_hard = sum(1 for item in sampled_items if item.get("difficulty", "easy") == "hard")
    faithfulness_status = "completed" if ollama_available else "skipped_ollama_unavailable"
    faithfulness_error: str | None = None

    if ollama_available and primary_report.get("status") == "completed":
        rec_lookup = {rec["id"]: rec for rec in primary_report["questions"]}
        for item in sampled_items:
            qid = item["id"]
            rec = rec_lookup[qid]
            chunks = primary_chunks.get(qid, [])[:top_k]
            try:
                t_e2e_start = time.perf_counter()
                answer = await generate_grounded_answer(
                    item["question"],
                    chunks,
                    answer_model=answer_model,
                    ollama_url=ollama_url,
                )
                e2e_ms = rec["retrieval_ms"] + (time.perf_counter() - t_e2e_start) * 1000.0
                verdict = await judge_faithfulness(
                    item["question"],
                    chunks,
                    answer,
                    judge_model=judge_model,
                    ollama_url=ollama_url,
                )
            except (HTTPException, httpx.HTTPError, ValueError) as exc:
                faithfulness_status = "failed_ollama_error"
                faithfulness_error = str(exc.detail if isinstance(exc, HTTPException) else exc)
                break

            e2e_latencies_ms.append(e2e_ms)
            faithfulness_scores.append(verdict["score"])
            faithfulness_records.append(
                {
                    "id": qid,
                    "difficulty": rec["difficulty"],
                    "generated_answer": answer,
                    "faithfulness": verdict,
                    "e2e_ms": round(e2e_ms, 3),
                }
            )

    p50_e2e = percentile(e2e_latencies_ms, 50)
    p95_e2e = percentile(e2e_latencies_ms, 95)

    faithfulness_summary: dict[str, Any] = {
        "status": faithfulness_status,
        "embedder": primary_key,
        "judge_model": judge_model,
        "answer_model": answer_model,
        "sample_size": len(sampled_items),
        "completed_samples": len(faithfulness_records),
        "easy_samples": sampled_easy,
        "hard_samples": sampled_hard,
        "mean_score": (
            round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
            if faithfulness_scores
            else None
        ),
        "questions": faithfulness_records,
    }
    if faithfulness_error:
        faithfulness_summary["error"] = faithfulness_error

    return {
        "status": "completed" if ollama_available else "retrieval_only_ollama_unavailable",
        "num_pdfs": len(pdf_paths),
        "ingested_chunks": primary_report["ingested_chunks"],
        "num_questions": len(golden_items),
        "top_k": top_k,
        "primary_embedder": primary_key,
        "embedders": embedder_reports,
        "hit_at_k": primary_report["hit_at_k"],
        "retrieval_latency_ms": primary_report["retrieval_latency_ms"],
        "faithfulness": faithfulness_summary,
        "end_to_end_latency_ms": {
            "p50": round(p50_e2e, 3) if p50_e2e is not None else None,
            "p95": round(p95_e2e, 3) if p95_e2e is not None else None,
        },
        "questions": primary_report["questions"],
    }


async def evaluate_router(
    *,
    ollama_available: bool,
    ollama_url: str,
    router_model: str,
    queries_path: Path = ROUTER_QUERIES_PATH,
) -> dict[str, Any]:
    """Evaluate intent router accuracy and 4x4 confusion matrix across 40 queries."""
    items: list[dict[str, str]] = json.loads(queries_path.read_text(encoding="utf-8"))
    if not ollama_available:
        return {
            "status": "skipped_ollama_unavailable",
            "model": router_model,
            "num_queries": len(items),
            "correct": None,
            "accuracy": None,
            "labels": list(VALID_ROUTES),
            "confusion_matrix": None,
            "predictions": [],
        }

    predictions: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    correct = 0

    for item in items:
        t0 = time.perf_counter()
        try:
            predicted = await classify_query(
                item["query"],
                base_url=ollama_url,
                model=router_model,
            )
        except (HTTPException, httpx.HTTPError, ValueError) as exc:
            err_msg = str(exc.detail if isinstance(exc, HTTPException) else exc)
            return {
                "status": "failed_ollama_error",
                "error": err_msg,
                "model": router_model,
                "num_queries": len(items),
                "correct": None,
                "accuracy": None,
                "labels": list(VALID_ROUTES),
                "confusion_matrix": None,
                "predictions": predictions,
            }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        is_correct = predicted == item["expected_route"]
        if is_correct:
            correct += 1
        predictions.append(
            {
                "id": item["id"],
                "expected_route": item["expected_route"],
                "predicted_route": predicted,
                "correct": is_correct,
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    matrix = build_confusion_matrix(predictions, VALID_ROUTES)
    p50_ms = percentile(latencies_ms, 50)
    p95_ms = percentile(latencies_ms, 95)
    return {
        "status": "completed",
        "model": router_model,
        "num_queries": len(items),
        "correct": correct,
        "accuracy": round(correct / len(items), 4) if items else 0.0,
        "labels": list(VALID_ROUTES),
        "confusion_matrix": matrix,
        "latency_ms": {
            "p50": round(p50_ms, 3) if p50_ms is not None else None,
            "p95": round(p95_ms, 3) if p95_ms is not None else None,
        },
        "predictions": predictions,
    }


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
    return f"{rate:.4f} ({hits}/{total})"


def _format_latency_cell(split_data: dict[str, Any], status: str) -> str:
    lat = split_data.get("retrieval_latency_ms") or {}
    if lat.get("p50") is None or lat.get("p95") is None:
        return f"N/A ({status})"
    return f"{lat['p50']:.2f} ms / {lat['p95']:.2f} ms"


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Format the evaluation report into Markdown summary and comparison tables."""
    rag = report["rag"]
    router = report["router"]

    faith_status = rag["faithfulness"]["status"]
    faithfulness_val = (
        f"{rag['faithfulness']['mean_score']:.4f}"
        if rag["faithfulness"]["mean_score"] is not None
        else f"N/A ({faith_status})"
    )
    e2e_p50 = (
        f"{rag['end_to_end_latency_ms']['p50']:.2f} ms"
        if rag["end_to_end_latency_ms"]["p50"] is not None
        else f"N/A ({faith_status})"
    )
    e2e_p95 = (
        f"{rag['end_to_end_latency_ms']['p95']:.2f} ms"
        if rag["end_to_end_latency_ms"]["p95"] is not None
        else f"N/A ({faith_status})"
    )
    router_acc = (
        f"{router['accuracy']:.4f} ({router['correct']}/{router['num_queries']})"
        if router["accuracy"] is not None
        else f"N/A ({router['status']})"
    )

    lines = [
        f"# IntelliDesk Evaluation Report ({report['timestamp']})",
        "",
        f"- **Ollama URL:** `{report['ollama_url']}` (reachable: `{report['ollama_available']}`)",
        f"- **Embed Model (Ollama):** `{report.get('embed_model', DEFAULT_OLLAMA_EMBED_MODEL)}`",
        f"- **Judge Model:** `{rag['faithfulness']['judge_model']}`",
        f"- **Answer Model:** `{rag['faithfulness']['answer_model']}`",
        f"- **Router Model:** `{router['model']}`",
        f"- **Corpus:** `{rag['num_pdfs']}` PDFs, `{rag['num_questions']}` questions",
        "",
        "## RAG Retrieval Comparison (Easy vs Hard)",
        "",
        "| Embedder | Model | Split | Questions | `doc_hit@1` | `page_hit@1` | "
        "`doc_hit@5` | `page_hit@5` | Retrieval `p50` / `p95` |",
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
                f"{_format_latency_cell(split_data, status)} |"
            )

    sample_size = rag["faithfulness"].get("sample_size", rag["num_questions"])
    easy_samples = rag["faithfulness"].get("easy_samples", 0)
    hard_samples = rag["faithfulness"].get("hard_samples", 0)

    lines.extend(
        [
            "",
            "## Summary Metrics",
            "",
            "| Suite | Metric | Value |",
            "|---|---|---|",
            f"| RAG Answer Faithfulness ({rag['faithfulness']['embedder']}, "
            f"{sample_size} Qs: {easy_samples} easy / {hard_samples} hard) | "
            f"Mean Judge Score | {faithfulness_val} |",
            f"| RAG End-to-End Latency ({sample_size} Qs) | `p50` / `p95` | "
            f"{e2e_p50} / {e2e_p95} |",
            f"| Router ({router['num_queries']} queries) | Accuracy | {router_acc} |",
            "",
            "## Router Confusion Matrix (Rows = Expected, Cols = Predicted)",
            "",
        ]
    )

    if router["confusion_matrix"] is None:
        lines.append(f"_Skipped: `{router['status']}`._")
    else:
        labels = router["labels"]
        header = "| Expected \\ Predicted | " + " | ".join(labels) + " |"
        sep = "|---|" + "|".join(["---:"] * len(labels)) + "|"
        lines.extend([header, sep])
        for exp in labels:
            counts = " | ".join(str(router["confusion_matrix"][exp][pred]) for pred in labels)
            lines.append(f"| `{exp}` | {counts} |")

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
    router_model: str | None = None,
    embed_model: str | None = None,
    embedder: str = "both",
    faithfulness_samples: int | None = 20,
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
        embed_model=resolved_embed,
        available_models=available_models,
        embedders=selected_embedders,
        faithfulness_samples=faithfulness_samples,
    )
    router_report = await evaluate_router(
        ollama_available=ollama_available,
        ollama_url=ollama_url,
        router_model=resolved_router,
    )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report: dict[str, Any] = {
        "timestamp": timestamp,
        "ollama_url": ollama_url,
        "ollama_available": ollama_available,
        "available_models": available_models,
        "embed_model": resolved_embed,
        "rag": rag_report,
        "router": router_report,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{timestamp}.json"
    md_path = results_dir / f"{timestamp}.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = render_markdown_summary(report)
    md_path.write_text(markdown, encoding="utf-8")
    return report, json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IntelliDesk RAG and router evaluations.")
    parser.add_argument("--k", type=int, default=RETRIEVAL_TOP_K, help="Top-k for hit@k.")
    parser.add_argument("--ollama-url", default=OLLAMA_BASE_URL, help="Ollama base URL.")
    parser.add_argument("--judge-model", default=None, help="Judge model for faithfulness.")
    parser.add_argument("--answer-model", default=None, help="Answer model for RAG generation.")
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
    parser.add_argument("--skip-llm", action="store_true", help="Skip Ollama-backed eval steps.")
    args = parser.parse_args()

    _, json_path, md_path = asyncio.run(
        run_eval(
            top_k=args.k,
            ollama_url=args.ollama_url,
            judge_model=args.judge_model,
            answer_model=args.answer_model,
            router_model=args.router_model,
            embed_model=args.embed_model,
            embedder=args.embedder,
            faithfulness_samples=args.faithfulness_samples,
            skip_llm=args.skip_llm,
        )
    )
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved JSON: {json_path}")
    print(f"Saved Markdown: {md_path}")


if __name__ == "__main__":
    main()
