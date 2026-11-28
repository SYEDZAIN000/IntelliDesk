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

from backend.agents.router import VALID_ROUTES, classify_query
from backend.config import CHUNK_OVERLAP, CHUNK_SIZE, OLLAMA_BASE_URL, OLLAMA_MODEL, RETRIEVAL_TOP_K
from backend.rag.retriever import get_ephemeral_chroma_client, ingest_pdf, retrieve
from eval.fixtures.generate_pdfs import SAMPLE_DOCUMENTS, generate_all_pdfs
from eval.metrics import (
    build_confusion_matrix,
    compute_hit_at_k,
    generate_grounded_answer,
    judge_faithfulness,
    percentile,
)

EVAL_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = EVAL_DIR / "fixtures"
PDF_DIR = FIXTURES_DIR / "pdfs"
GOLDEN_QA_PATH = FIXTURES_DIR / "golden_qa.json"
ROUTER_QUERIES_PATH = FIXTURES_DIR / "router_queries.json"
RESULTS_DIR = EVAL_DIR / "results"


async def check_ollama_available(ollama_url: str, timeout: float = 2.0) -> tuple[bool, list[str]]:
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


def _ensure_sample_pdfs(pdf_dir: Path = PDF_DIR) -> list[Path]:
    expected = [pdf_dir / name for name in SAMPLE_DOCUMENTS]
    if all(path.exists() for path in expected):
        return expected
    return generate_all_pdfs(pdf_dir)


async def evaluate_rag(
    *,
    top_k: int,
    ollama_available: bool,
    ollama_url: str,
    answer_model: str,
    judge_model: str,
    pdf_dir: Path = PDF_DIR,
    golden_path: Path = GOLDEN_QA_PATH,
) -> dict[str, Any]:
    """Run RAG ingestion, hit@k retrieval, latency, and optional LLM-as-judge faithfulness."""
    pdf_paths = _ensure_sample_pdfs(pdf_dir)
    golden_items: list[dict[str, Any]] = json.loads(golden_path.read_text(encoding="utf-8"))

    retrieval_latencies_ms: list[float] = []
    e2e_latencies_ms: list[float] = []
    faithfulness_scores: list[float] = []
    doc_hits = {1: 0, 3: 0, top_k: 0}
    page_hits = {1: 0, 3: 0, top_k: 0}
    per_question: list[dict[str, Any]] = []

    chroma_client = get_ephemeral_chroma_client()
    collection_name = f"eval_golden_pdfs_{int(time.time() * 1000)}"
    ingested_chunks = 0
    for pdf_path in pdf_paths:
        ingested_chunks += ingest_pdf(
            pdf_path,
            collection_name=collection_name,
            client=chroma_client,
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
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        retrieval_latencies_ms.append(retrieval_ms)

        record: dict[str, Any] = {
            "id": item["id"],
            "pdf": item["pdf"],
            "source_page": item["source_page"],
            "retrieval_ms": round(retrieval_ms, 3),
            "hits": {},
        }
        for k_val in sorted({1, 3, top_k}):
            d_hit, p_hit = compute_hit_at_k(chunks, item["pdf"], item["source_page"], k_val)
            if d_hit:
                doc_hits[k_val] += 1
            if p_hit:
                page_hits[k_val] += 1
            record["hits"][f"@{k_val}"] = {"doc": d_hit, "page": p_hit}

        if ollama_available:
            t_e2e_start = time.perf_counter()
            answer = await generate_grounded_answer(
                item["question"],
                chunks[:top_k],
                answer_model=answer_model,
                ollama_url=ollama_url,
            )
            e2e_ms = retrieval_ms + (time.perf_counter() - t_e2e_start) * 1000.0
            e2e_latencies_ms.append(e2e_ms)

            verdict = await judge_faithfulness(
                item["question"],
                chunks[:top_k],
                answer,
                judge_model=judge_model,
                ollama_url=ollama_url,
            )
            faithfulness_scores.append(verdict["score"])
            record["generated_answer"] = answer
            record["faithfulness"] = verdict
            record["e2e_ms"] = round(e2e_ms, 3)

        per_question.append(record)

    total = len(golden_items)
    hit_summary = {
        f"@{k_val}": {
            "doc_hit_rate": round(doc_hits[k_val] / total, 4) if total else 0.0,
            "page_hit_rate": round(page_hits[k_val] / total, 4) if total else 0.0,
            "doc_hits": doc_hits[k_val],
            "page_hits": page_hits[k_val],
        }
        for k_val in sorted({1, 3, top_k})
    }

    p50_ret = percentile(retrieval_latencies_ms, 50)
    p95_ret = percentile(retrieval_latencies_ms, 95)
    p50_e2e = percentile(e2e_latencies_ms, 50)
    p95_e2e = percentile(e2e_latencies_ms, 95)

    return {
        "status": "completed" if ollama_available else "retrieval_only_ollama_unavailable",
        "num_pdfs": len(pdf_paths),
        "ingested_chunks": ingested_chunks,
        "num_questions": total,
        "top_k": top_k,
        "hit_at_k": hit_summary,
        "retrieval_latency_ms": {
            "p50": round(p50_ret, 3) if p50_ret is not None else None,
            "p95": round(p95_ret, 3) if p95_ret is not None else None,
        },
        "faithfulness": {
            "status": "completed" if ollama_available else "skipped_ollama_unavailable",
            "judge_model": judge_model,
            "answer_model": answer_model,
            "mean_score": (
                round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
                if faithfulness_scores
                else None
            ),
        },
        "end_to_end_latency_ms": {
            "p50": round(p50_e2e, 3) if p50_e2e is not None else None,
            "p95": round(p95_e2e, 3) if p95_e2e is not None else None,
        },
        "questions": per_question,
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
        predicted = await classify_query(
            item["query"],
            base_url=ollama_url,
            model=router_model,
        )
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


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Format the evaluation report into Markdown summary tables."""
    rag = report["rag"]
    router = report["router"]
    top_k = rag["top_k"]
    hit_k = rag["hit_at_k"][f"@{top_k}"]
    hit_1 = rag["hit_at_k"]["@1"]

    faithfulness_val = (
        f"{rag['faithfulness']['mean_score']:.4f}"
        if rag["faithfulness"]["mean_score"] is not None
        else f"N/A ({rag['faithfulness']['status']})"
    )
    e2e_p50 = (
        f"{rag['end_to_end_latency_ms']['p50']:.2f} ms"
        if rag["end_to_end_latency_ms"]["p50"] is not None
        else "N/A (Ollama unavailable)"
    )
    e2e_p95 = (
        f"{rag['end_to_end_latency_ms']['p95']:.2f} ms"
        if rag["end_to_end_latency_ms"]["p95"] is not None
        else "N/A (Ollama unavailable)"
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
        f"- **Judge Model:** `{rag['faithfulness']['judge_model']}`",
        f"- **Answer Model:** `{rag['faithfulness']['answer_model']}`",
        f"- **Router Model:** `{router['model']}`",
        "",
        "## Summary Metrics",
        "",
        "| Suite | Metric | Value |",
        "|---|---|---|",
        f"| RAG ({rag['num_questions']} Qs / {rag['num_pdfs']} PDFs) | `doc_hit@1` | "
        f"{hit_1['doc_hit_rate']:.4f} ({hit_1['doc_hits']}/{rag['num_questions']}) |",
        f"| RAG ({rag['num_questions']} Qs / {rag['num_pdfs']} PDFs) | `page_hit@1` | "
        f"{hit_1['page_hit_rate']:.4f} ({hit_1['page_hits']}/{rag['num_questions']}) |",
        f"| RAG ({rag['num_questions']} Qs / {rag['num_pdfs']} PDFs) | `doc_hit@{top_k}` | "
        f"{hit_k['doc_hit_rate']:.4f} ({hit_k['doc_hits']}/{rag['num_questions']}) |",
        f"| RAG ({rag['num_questions']} Qs / {rag['num_pdfs']} PDFs) | `page_hit@{top_k}` | "
        f"{hit_k['page_hit_rate']:.4f} ({hit_k['page_hits']}/{rag['num_questions']}) |",
        "| RAG Retrieval Latency | `p50` / `p95` | "
        f"{rag['retrieval_latency_ms']['p50']:.2f} ms / "
        f"{rag['retrieval_latency_ms']['p95']:.2f} ms |",
        f"| RAG Answer Faithfulness | Mean Judge Score | {faithfulness_val} |",
        f"| RAG End-to-End Latency | `p50` / `p95` | {e2e_p50} / {e2e_p95} |",
        f"| Router ({router['num_queries']} queries) | Accuracy | {router_acc} |",
        "",
        "## Router Confusion Matrix (Rows = Expected, Cols = Predicted)",
        "",
    ]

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


async def run_eval(
    *,
    top_k: int = RETRIEVAL_TOP_K,
    ollama_url: str = OLLAMA_BASE_URL,
    judge_model: str | None = None,
    answer_model: str | None = None,
    router_model: str | None = None,
    skip_llm: bool = False,
    results_dir: Path = RESULTS_DIR,
) -> tuple[dict[str, Any], Path, Path]:
    """Run the full evaluation suite and persist JSON + Markdown outputs."""
    resolved_judge = judge_model or os.getenv("EVAL_JUDGE_MODEL", OLLAMA_MODEL)
    resolved_answer = answer_model or os.getenv("EVAL_ANSWER_MODEL", OLLAMA_MODEL)
    resolved_router = router_model or os.getenv("EVAL_ROUTER_MODEL", OLLAMA_MODEL)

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
    parser.add_argument("--skip-llm", action="store_true", help="Skip Ollama-backed eval steps.")
    args = parser.parse_args()

    _, json_path, md_path = asyncio.run(
        run_eval(
            top_k=args.k,
            ollama_url=args.ollama_url,
            judge_model=args.judge_model,
            answer_model=args.answer_model,
            router_model=args.router_model,
            skip_llm=args.skip_llm,
        )
    )
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved JSON: {json_path}")
    print(f"Saved Markdown: {md_path}")


if __name__ == "__main__":
    main()
