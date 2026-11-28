"""Metrics, confusion matrix, and LLM-as-judge helpers for IntelliDesk evals."""

import json
import math
import re
from typing import Any

from backend.llm.provider import OllamaProvider
from backend.rag.retriever import format_untrusted_context

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict RAG faithfulness judge. Given a question, retrieved context, "
    "and a candidate answer, score whether every claim in the answer is directly "
    "supported by the retrieved context without fabrication.\n"
    'Respond with ONLY valid JSON: {"score": <float between 0.0 and 1.0>, "reason": "<short>"}.'
)

_ANSWER_SYSTEM_PROMPT = (
    "Answer the user question concisely using ONLY the retrieved document excerpts below. "
    "If the excerpts do not contain the answer, say so explicitly."
)


def percentile(values: list[float], pct: float) -> float | None:
    """Compute a linear-interpolated percentile (e.g., pct=50 or 95)."""
    if not values:
        return None
    if pct < 0 or pct > 100:
        raise ValueError("pct must be between 0 and 100.")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def compute_hit_at_k(
    retrieved: list[dict[str, Any]],
    expected_pdf: str,
    expected_page: int,
    k: int,
) -> tuple[bool, bool]:
    """Return (doc_hit, page_hit) within the top-k retrieved chunks."""
    top = retrieved[:k]
    doc_hit = any((item.get("metadata") or {}).get("source") == expected_pdf for item in top)
    page_hit = any(
        (item.get("metadata") or {}).get("source") == expected_pdf
        and (item.get("metadata") or {}).get("page") == expected_page
        for item in top
    )
    return doc_hit, page_hit


def summarize_retrieval_hits(
    records: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 5),
) -> dict[str, Any]:
    """Aggregate doc_hit@k, page_hit@k, and retrieval latency percentiles for a slice."""
    total = len(records)
    latencies = [float(r["retrieval_ms"]) for r in records if r.get("retrieval_ms") is not None]
    hit_summary: dict[str, Any] = {}
    for k_val in sorted(set(ks)):
        key = f"@{k_val}"
        doc_hits = sum(1 for r in records if (r.get("hits") or {}).get(key, {}).get("doc"))
        page_hits = sum(1 for r in records if (r.get("hits") or {}).get(key, {}).get("page"))
        hit_summary[key] = {
            "doc_hit_rate": round(doc_hits / total, 4) if total else 0.0,
            "page_hit_rate": round(page_hits / total, 4) if total else 0.0,
            "doc_hits": doc_hits,
            "page_hits": page_hits,
        }

    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    return {
        "num_questions": total,
        "hit_at_k": hit_summary,
        "retrieval_latency_ms": {
            "p50": round(p50, 3) if p50 is not None else None,
            "p95": round(p95, 3) if p95 is not None else None,
        },
    }


def _evenly_spaced_subset(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    if count == 1:
        return [items[0]]
    return [items[(i * len(items)) // count] for i in range(count)]


def sample_balanced_questions(
    items: list[dict[str, Any]],
    sample_size: int | None,
) -> list[dict[str, Any]]:
    """Deterministically sample up to `sample_size` questions balanced across easy/hard."""
    if sample_size is None or sample_size >= len(items):
        return list(items)
    if sample_size <= 0:
        return []

    easy_items = [item for item in items if item.get("difficulty", "easy") == "easy"]
    hard_items = [item for item in items if item.get("difficulty", "easy") == "hard"]
    other_items = [
        item for item in items if item.get("difficulty", "easy") not in {"easy", "hard"}
    ]

    easy_target = min(len(easy_items), sample_size // 2)
    hard_target = min(len(hard_items), sample_size - easy_target)
    remaining = sample_size - easy_target - hard_target
    if remaining > 0 and len(easy_items) > easy_target:
        extra_easy = min(remaining, len(easy_items) - easy_target)
        easy_target += extra_easy
        remaining -= extra_easy
    if remaining > 0 and len(hard_items) > hard_target:
        extra_hard = min(remaining, len(hard_items) - hard_target)
        hard_target += extra_hard
        remaining -= extra_hard

    sampled = _evenly_spaced_subset(easy_items, easy_target) + _evenly_spaced_subset(
        hard_items, hard_target
    )
    if remaining > 0 and other_items:
        sampled.extend(_evenly_spaced_subset(other_items, remaining))
    return sampled


def build_confusion_matrix(
    records: list[dict[str, str]],
    labels: tuple[str, ...],
) -> dict[str, dict[str, int]]:
    """Build a row=expected, col=predicted confusion matrix across labels."""
    matrix: dict[str, dict[str, int]] = {
        expected: {predicted: 0 for predicted in labels} for expected in labels
    }
    for row in records:
        exp = row["expected_route"]
        pred = row["predicted_route"]
        if exp in matrix and pred in matrix[exp]:
            matrix[exp][pred] += 1
    return matrix


def parse_judge_score(raw_text: str) -> dict[str, Any]:
    """Parse an LLM judge JSON payload into a clamped [0.0, 1.0] score and reason."""
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            score = float(parsed["score"])
            score = max(0.0, min(1.0, score))
            reason = str(parsed.get("reason", "")).strip()
            return {"score": score, "reason": reason}
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass

    num_match = re.search(r"(1(?:\.0+)?|0(?:\.\d+)?)", cleaned)
    if num_match:
        return {"score": float(num_match.group(1)), "reason": cleaned[:200]}
    raise ValueError(f"Could not parse judge score from output: {raw_text[:200]}")


async def generate_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    *,
    answer_model: str,
    ollama_url: str,
    think: bool | None = False,
) -> str:
    """Generate an answer grounded in untrusted retrieved chunks via Ollama."""
    context = format_untrusted_context(chunks)
    messages = [
        {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
    ]
    provider = OllamaProvider(base_url=ollama_url)
    llm_resp = await provider.chat(
        messages,
        model=answer_model,
        temperature=0,
        think=think,
        timeout=120.0,
    )
    return llm_resp.content.strip()


async def judge_faithfulness(
    question: str,
    chunks: list[dict[str, Any]],
    answer: str,
    *,
    judge_model: str,
    ollama_url: str,
) -> dict[str, Any]:
    """Score answer faithfulness against retrieved context using a configurable judge model."""
    context = format_untrusted_context(chunks)
    prompt = (
        f"Question:\n{question}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Candidate Answer:\n{answer}"
    )
    provider = OllamaProvider(base_url=ollama_url)
    llm_resp = await provider.chat(
        [
            {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=judge_model,
        temperature=0,
        think=False,
        timeout=120.0,
    )
    return parse_judge_score(llm_resp.content)
