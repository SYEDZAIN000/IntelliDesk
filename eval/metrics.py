"""Metrics, confusion matrix, and LLM-as-judge helpers for IntelliDesk evals."""

import json
import math
import os
import re
from typing import Any

from backend.llm.provider import AnthropicProvider, OllamaProvider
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


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Compute a 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return (round(low, 4), round(high, 4))


def summarize_latencies(
    values_ms: list[float],
    *,
    outlier_threshold_ms: float = 60_000.0,
    min_n_for_p95: int = 20,
) -> dict[str, Any]:
    """Summarize latencies in ms, excluding >60s outliers and omitting p95 when n < 20."""
    outliers = [round(float(v), 3) for v in values_ms if float(v) > outlier_threshold_ms]
    clean = [float(v) for v in values_ms if float(v) <= outlier_threshold_ms]
    p50 = percentile(clean, 50)
    p95 = percentile(clean, 95) if len(clean) >= min_n_for_p95 else None
    return {
        "n": len(values_ms),
        "n_used": len(clean),
        "p50": round(p50, 3) if p50 is not None else None,
        "p95": round(p95, 3) if p95 is not None else None,
        "outliers_ms": outliers,
        "outlier_count": len(outliers),
    }


def summarize_retrieval_hits(
    records: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 5),
) -> dict[str, Any]:
    """Aggregate doc_hit@k, page_hit@k, Wilson 95% CIs, and retrieval latency percentiles."""
    total = len(records)
    latencies = [float(r["retrieval_ms"]) for r in records if r.get("retrieval_ms") is not None]
    hit_summary: dict[str, Any] = {}
    for k_val in sorted(set(ks)):
        key = f"@{k_val}"
        doc_hits = sum(1 for r in records if (r.get("hits") or {}).get(key, {}).get("doc"))
        page_hits = sum(1 for r in records if (r.get("hits") or {}).get(key, {}).get("page"))
        doc_ci = wilson_interval(doc_hits, total)
        page_ci = wilson_interval(page_hits, total)
        hit_summary[key] = {
            "doc_hit_rate": round(doc_hits / total, 4) if total else 0.0,
            "page_hit_rate": round(page_hits / total, 4) if total else 0.0,
            "doc_hits": doc_hits,
            "page_hits": page_hits,
            "doc_hit_ci95": [doc_ci[0], doc_ci[1]],
            "page_hit_ci95": [page_ci[0], page_ci[1]],
        }

    return {
        "num_questions": total,
        "hit_at_k": hit_summary,
        "retrieval_latency_ms": summarize_latencies(latencies),
    }


_FACT_STOPWORDS = frozenset(
    {
        "about",
        "across",
        "after",
        "against",
        "alongside",
        "also",
        "among",
        "another",
        "around",
        "averaged",
        "achieved",
        "before",
        "being",
        "below",
        "between",
        "both",
        "called",
        "contains",
        "controlled",
        "could",
        "during",
        "each",
        "every",
        "following",
        "four",
        "from",
        "handled",
        "have",
        "include",
        "included",
        "inside",
        "into",
        "measured",
        "median",
        "most",
        "must",
        "only",
        "other",
        "percent",
        "prior",
        "reached",
        "reduced",
        "remained",
        "require",
        "requires",
        "restricted",
        "returned",
        "returns",
        "rose",
        "runs",
        "ship",
        "should",
        "single",
        "stood",
        "such",
        "tail",
        "targets",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "three",
        "through",
        "total",
        "under",
        "uses",
        "using",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "within",
        "would",
    }
)
_TECH_OR_NUM_TOKEN_RE = re.compile(
    r"<[^>]+>|%[A-Za-z0-9_-]+|\b\d+(?:\.\d+)*\b|"
    r"\b[A-Za-z0-9]+(?:[._:/-][A-Za-z0-9]+)+\b|\b[A-Z][A-Z0-9_]{1,}\b"
)
_WORD_FACT_RE = re.compile(r"[A-Za-z0-9_.:/-]{4,}")


def _normalize_fact_text(text: str) -> str:
    normalized = text.lower().replace(" percent", "%")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def extract_expected_facts(expected_answer: str) -> list[str]:
    """Extract deterministic expected fact tokens from a golden expected_answer."""
    raw = expected_answer.strip()
    if not raw:
        return []

    facts: list[str] = []
    seen: set[str] = set()
    for match in _TECH_OR_NUM_TOKEN_RE.findall(raw):
        cleaned = match.strip(".,;:()[]{}\"'")
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            facts.append(cleaned)

    if len(facts) < 2:
        for word in _WORD_FACT_RE.findall(raw):
            cleaned = word.strip(".,;:()[]{}\"'")
            key = cleaned.lower()
            if (
                cleaned
                and key not in seen
                and key not in _FACT_STOPWORDS
                and not key.isdigit()
            ):
                seen.add(key)
                facts.append(cleaned)

    return facts


def compute_deterministic_fact_match(answer: str, expected_answer: str) -> dict[str, Any]:
    """Check presence or absence of expected_answer fact substrings in an answer.

    Note: this is a deterministic recall check for expected facts present/missing;
    it does not detect extra ungrounded or fabricated claims.
    """
    facts = extract_expected_facts(expected_answer)
    if not facts:
        return {
            "expected_facts": [],
            "matched_facts": [],
            "missing_facts": [],
            "total_facts": 0,
            "fact_match_score": 1.0,
            "all_facts_present": True,
        }

    norm_answer = _normalize_fact_text(answer)
    matched: list[str] = []
    missing: list[str] = []
    for fact in facts:
        norm_fact = _normalize_fact_text(fact)
        if norm_fact in norm_answer:
            matched.append(fact)
        else:
            missing.append(fact)

    total = len(facts)
    return {
        "expected_facts": facts,
        "matched_facts": matched,
        "missing_facts": missing,
        "total_facts": total,
        "fact_match_score": round(len(matched) / total, 4),
        "all_facts_present": len(missing) == 0,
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
    answer_provider: str = "ollama",
    think: bool | None = False,
) -> str:
    """Generate an answer grounded in untrusted retrieved chunks via Ollama or Anthropic."""
    context = format_untrusted_context(chunks)
    messages = [
        {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
    ]
    selected = answer_provider.strip().lower()
    if selected == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip() or None
        provider = AnthropicProvider(api_key=api_key, strong_model=answer_model)
        llm_resp = await provider.chat(
            messages,
            model=answer_model,
            temperature=0,
            timeout=120.0,
        )
        return llm_resp.content.strip()
    if selected == "ollama":
        provider_ol = OllamaProvider(base_url=ollama_url)
        llm_resp = await provider_ol.chat(
            messages,
            model=answer_model,
            temperature=0,
            think=think,
            timeout=120.0,
        )
        return llm_resp.content.strip()
    raise ValueError(f"Unsupported answer_provider: {answer_provider!r}")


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
