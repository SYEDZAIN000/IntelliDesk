"""Metrics, confusion matrix, and LLM-as-judge helpers for IntelliDesk evals."""

import json
import math
import os
import re
from collections.abc import Sequence
from typing import Any

from backend.llm.provider import AnthropicProvider, OllamaProvider
from backend.rag.retriever import format_untrusted_context

_LEGACY_JUDGE_SYSTEM_PROMPT = (
    "You are a strict RAG faithfulness judge. Given a question, retrieved context, "
    "and a candidate answer, score whether every claim in the answer is directly "
    "supported by the retrieved context without fabrication.\n"
    'Respond with ONLY valid JSON: {"score": <float between 0.0 and 1.0>, "reason": "<short>"}.'
)

_REF_JUDGE_SYSTEM_PROMPT = (
    "You are a strict reference-based QA evaluation judge. Given a question, "
    "the reference expected answer, and a candidate answer, classify the candidate as "
    '"correct", "incorrect", or "refusal".\n'
    '- "refusal": the candidate declines to answer or states the documents do not provide '
    "or contain the information.\n"
    '- "correct": the candidate accurately states the key facts matching the expected answer '
    "without refusal or contradiction.\n"
    '- "incorrect": the candidate answers wrongly, contradicts the expected answer, or omits '
    "essential facts.\n"
    "Respond with ONLY valid JSON: "
    '{"verdict": "correct" | "incorrect" | "refusal", "reason": "<short>"}.'
)

VALID_JUDGE_VERDICTS: tuple[str, ...] = ("correct", "incorrect", "refusal")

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
    mean_val = (sum(clean) / len(clean)) if clean else None
    return {
        "n": len(values_ms),
        "n_used": len(clean),
        "mean": round(mean_val, 3) if mean_val is not None else None,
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
    normalized = text.lower().replace("&lt;", "<").replace("&gt;", ">")
    normalized = normalized.replace(" percent", "%")
    normalized = re.sub(r"\bmilliseconds?\b", "ms", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _coerce_fact_aliases(fact: str | Sequence[str]) -> tuple[str, tuple[str, ...]]:
    if isinstance(fact, str):
        return fact, (fact,)
    aliases = tuple(str(item) for item in fact if str(item).strip())
    if not aliases:
        return "", ()
    label = aliases[0] if len(aliases) == 1 else " / ".join(aliases)
    return label, aliases


def _fact_matches_normalized(norm_text: str, aliases: tuple[str, ...]) -> bool:
    for alias in aliases:
        norm_alias = _normalize_fact_text(alias)
        if not norm_alias:
            continue
        if norm_alias.isdigit():
            if re.search(rf"(?<!\w){re.escape(norm_alias)}(?!\w)", norm_text):
                return True
        elif norm_alias in norm_text:
            return True
    return False


def _match_required_facts(
    text: str,
    required_facts: Sequence[str | Sequence[str]],
) -> tuple[list[str], list[str], list[str]]:
    labels: list[str] = []
    matched: list[str] = []
    missing: list[str] = []
    norm_text = _normalize_fact_text(text)

    for raw_fact in required_facts:
        label, aliases = _coerce_fact_aliases(raw_fact)
        if not label:
            continue
        labels.append(label)
        if _fact_matches_normalized(norm_text, aliases):
            matched.append(label)
        else:
            missing.append(label)
    return labels, matched, missing


def build_answer_context(
    chunks: list[dict[str, Any]],
    *,
    max_context_chars: int | None = None,
    include_untrusted_preamble: bool = True,
) -> str:
    """Format retrieved chunks and optionally apply character-budget truncation."""
    context = format_untrusted_context(
        chunks,
        include_untrusted_preamble=include_untrusted_preamble,
    )
    if (
        max_context_chars is not None
        and max_context_chars >= 0
        and len(context) > max_context_chars
    ):
        return context[:max_context_chars]
    return context


_RERANK_STOPWORDS = frozenset(
    {
        "about",
        "across",
        "and",
        "are",
        "between",
        "can",
        "could",
        "did",
        "does",
        "for",
        "from",
        "how",
        "into",
        "over",
        "should",
        "that",
        "the",
        "these",
        "this",
        "those",
        "under",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
    }
)
_RERANK_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")


def rerank_chunks_by_keyword_overlap(
    question: str,
    chunks: list[dict[str, Any]],
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Rerank retrieved chunks by question keyword overlap without an external cross-encoder."""
    if top_k <= 0 or not chunks:
        return []
    q_tokens = {
        tok
        for tok in _RERANK_TOKEN_RE.findall(question.lower())
        if tok not in _RERANK_STOPWORDS
    }
    if not q_tokens:
        return list(chunks[:top_k])

    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, chunk in enumerate(chunks):
        c_tokens = set(_RERANK_TOKEN_RE.findall(str(chunk.get("text", "")).lower()))
        overlap = len(q_tokens & c_tokens)
        scored.append((overlap, -idx, chunk))
    scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    return [entry[2] for entry in scored[:top_k]]


def check_facts_in_context(
    context: str,
    required_facts: Sequence[str | Sequence[str]],
) -> dict[str, Any]:
    """Check whether required facts appear in the exact formatted context passed to the model."""
    labels, in_context, missing = _match_required_facts(context, required_facts)
    total = len(labels)
    return {
        "required_facts": labels,
        "facts_in_context": in_context,
        "facts_missing_from_context": missing,
        "total_facts": total,
        "context_fact_recall": round(len(in_context) / total, 4) if total else 1.0,
        "all_facts_in_context": len(missing) == 0,
    }


def compute_curated_fact_match(
    answer: str,
    required_facts: Sequence[str | Sequence[str]],
) -> dict[str, Any]:
    """Check presence or absence of human-curated required_facts in a candidate answer."""
    labels, matched, missing = _match_required_facts(answer, required_facts)
    total = len(labels)
    return {
        "required_facts": labels,
        "matched_facts": matched,
        "missing_facts": missing,
        "total_facts": total,
        "fact_match_score": round(len(matched) / total, 4) if total else 1.0,
        "all_facts_present": len(missing) == 0,
    }


_REFUSAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "does_not_provide_or_mention",
        re.compile(
            r"\b(?:does|do)\s+not\s+(?:explicitly\s+)?"
            r"(?:provide|contain|mention|state|specify|include|indicate|cover)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_information",
        re.compile(
            r"\bno\s+(?:explicit\s+|specific\s+|available\s+)?information\s+"
            r"(?:about|regarding|on|for|is|was|provided|available|found)\b"
            r"|\bthere\s+is\s+no\s+information\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no_mention",
        re.compile(r"\bno\s+(?:explicit\s+)?mention\s+of\b", re.IGNORECASE),
    ),
    (
        "not_mentioned_in_context",
        re.compile(
            r"\b(?:is|are|was|were)\s+not\s+(?:explicitly\s+)?"
            r"(?:provided|contained|mentioned|stated|specified|included)\s+in\b",
            re.IGNORECASE,
        ),
    ),
    (
        "not_in_provided_context",
        re.compile(
            r"\bnot\s+(?:specified|mentioned|provided|stated|included)\s+in\s+"
            r"(?:the\s+)?(?:provided|retrieved|given)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cannot_determine_from_context",
        re.compile(
            r"\b(?:cannot|can't|could\s+not|couldn't|unable\s+to)\s+"
            r"(?:determine|answer|find|verify)\b.*\b"
            r"(?:provided|retrieved|document|documents|excerpt|excerpts|context)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "retrieved_doc_does_not",
        re.compile(
            r"\b(?:provided|retrieved)\s+(?:document|documents|excerpt|excerpts|context|text)\s+"
            r"(?:does|do)\s+not\b",
            re.IGNORECASE,
        ),
    ),
    (
        "insufficient_information",
        re.compile(r"\binsufficient\s+information\b", re.IGNORECASE),
    ),
    (
        "not_found",
        re.compile(r"\bnot\s+found\b", re.IGNORECASE),
    ),
)


def detect_refusal(answer: str) -> dict[str, Any]:
    """Detect generic refusal or abstention phrasing in a candidate answer."""
    text = answer.strip()
    if not text:
        return {"is_refusal": False, "matched_pattern": None}
    for name, pattern in _REFUSAL_PATTERNS:
        if pattern.search(text):
            return {"is_refusal": True, "matched_pattern": name}
    return {"is_refusal": False, "matched_pattern": None}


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


def parse_reference_judge_verdict(raw_text: str) -> dict[str, Any]:
    """Parse reference-based judge output into verdict ('correct'|'incorrect'|'refusal')."""
    cleaned = raw_text.strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            verdict = str(parsed.get("verdict", "")).strip().lower()
            if verdict in VALID_JUDGE_VERDICTS:
                reason = str(parsed.get("reason", "")).strip()
                return {
                    "verdict": verdict,
                    "score": 1.0 if verdict == "correct" else 0.0,
                    "reason": reason,
                }
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass

    verdict_match = re.search(r"\b(refusal|incorrect|correct)\b", cleaned.lower())
    if verdict_match:
        verdict = verdict_match.group(1)
        return {
            "verdict": verdict,
            "score": 1.0 if verdict == "correct" else 0.0,
            "reason": cleaned[:200],
        }
    raise ValueError(f"Could not parse reference judge verdict from output: {raw_text[:200]}")


async def generate_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    *,
    answer_model: str,
    ollama_url: str,
    answer_provider: str = "ollama",
    think: bool | None = False,
    context: str | None = None,
    max_context_chars: int | None = None,
    include_untrusted_preamble: bool = True,
    system_prompt: str | None = None,
    few_shot_messages: list[dict[str, str]] | None = None,
    num_gpu: int | None = None,
    timeout: float = 120.0,
) -> str:
    """Generate an answer grounded in retrieved chunks via Ollama or Anthropic."""
    resolved_context = (
        context
        if context is not None
        else build_answer_context(
            chunks,
            max_context_chars=max_context_chars,
            include_untrusted_preamble=include_untrusted_preamble,
        )
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt or _ANSWER_SYSTEM_PROMPT},
    ]
    if few_shot_messages:
        messages.extend(few_shot_messages)
    messages.append({"role": "user", "content": f"{resolved_context}\n\nQuestion: {question}"})

    selected = answer_provider.strip().lower()
    if selected == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip() or None
        provider = AnthropicProvider(api_key=api_key, strong_model=answer_model)
        llm_resp = await provider.chat(
            messages,
            model=answer_model,
            temperature=0,
            timeout=timeout,
        )
        return llm_resp.content.strip()
    if selected == "ollama":
        provider_ol = OllamaProvider(base_url=ollama_url)
        llm_resp = await provider_ol.chat(
            messages,
            model=answer_model,
            temperature=0,
            think=think,
            num_gpu=num_gpu,
            timeout=timeout,
        )
        return llm_resp.content.strip()
    raise ValueError(f"Unsupported answer_provider: {answer_provider!r}")


async def judge_reference_based(
    question: str,
    expected_answer: str,
    answer: str,
    *,
    judge_model: str,
    ollama_url: str,
) -> dict[str, Any]:
    """Classify candidate answer vs reference expected_answer as correct/incorrect/refusal."""
    prompt = (
        f"Question:\n{question}\n\n"
        f"Expected Answer:\n{expected_answer}\n\n"
        f"Candidate Answer:\n{answer}"
    )
    provider = OllamaProvider(base_url=ollama_url)
    llm_resp = await provider.chat(
        [
            {"role": "system", "content": _REF_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=judge_model,
        temperature=0,
        think=False,
        timeout=120.0,
    )
    return parse_reference_judge_verdict(llm_resp.content)


async def judge_faithfulness_legacy(
    question: str,
    chunks: list[dict[str, Any]],
    answer: str,
    *,
    judge_model: str,
    ollama_url: str,
) -> dict[str, Any]:
    """Legacy context-only faithfulness judge kept for reference."""
    context = format_untrusted_context(chunks)
    prompt = (
        f"Question:\n{question}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Candidate Answer:\n{answer}"
    )
    provider = OllamaProvider(base_url=ollama_url)
    llm_resp = await provider.chat(
        [
            {"role": "system", "content": _LEGACY_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        model=judge_model,
        temperature=0,
        think=False,
        timeout=120.0,
    )
    return parse_judge_score(llm_resp.content)


def compute_cohens_kappa(
    labels_a: list[str],
    labels_b: list[str],
    categories: tuple[str, ...] = VALID_JUDGE_VERDICTS,
) -> float | None:
    """Compute Cohen's kappa agreement score across paired categorical labels."""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have equal length.")
    total = len(labels_a)
    if total == 0:
        return None

    observed = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / total
    expected = 0.0
    for cat in categories:
        count_a = sum(1 for a in labels_a if a == cat)
        count_b = sum(1 for b in labels_b if b == cat)
        expected += (count_a / total) * (count_b / total)

    if math.isclose(expected, 1.0, abs_tol=1e-12):
        return 1.0 if math.isclose(observed, 1.0, abs_tol=1e-12) else 0.0
    return round((observed - expected) / (1.0 - expected), 4)


def compute_judge_agreement(
    human_items: list[dict[str, Any]],
    judge_verdicts_by_id: dict[str, str],
) -> dict[str, Any]:
    """Compare reference-judge verdicts against filled human_labels.json annotations."""
    paired_human: list[str] = []
    paired_judge: list[str] = []
    paired_ids: list[str] = []

    for item in human_items:
        qid = str(item.get("id", ""))
        raw_human = item.get("human_label")
        if raw_human is None:
            continue
        human_label = str(raw_human).strip().lower()
        if human_label not in VALID_JUDGE_VERDICTS:
            continue
        judge_label = str(judge_verdicts_by_id.get(qid, "")).strip().lower()
        if judge_label not in VALID_JUDGE_VERDICTS:
            continue
        paired_ids.append(qid)
        paired_human.append(human_label)
        paired_judge.append(judge_label)

    total_template = len(human_items)
    num_labeled = len(paired_human)
    if num_labeled == 0:
        return {
            "status": "pending_human_labels",
            "total_template_items": total_template,
            "num_labeled": 0,
            "percent_agreement": None,
            "cohens_kappa": None,
            "confusion_matrix": None,
            "paired_ids": [],
        }

    matches = sum(1 for h, j in zip(paired_human, paired_judge, strict=True) if h == j)
    agreement = round(matches / num_labeled, 4)
    kappa = compute_cohens_kappa(paired_human, paired_judge, VALID_JUDGE_VERDICTS)
    matrix: dict[str, dict[str, int]] = {
        h: {j: 0 for j in VALID_JUDGE_VERDICTS} for h in VALID_JUDGE_VERDICTS
    }
    for h, j in zip(paired_human, paired_judge, strict=True):
        matrix[h][j] += 1

    return {
        "status": "completed",
        "total_template_items": total_template,
        "num_labeled": num_labeled,
        "exact_matches": matches,
        "percent_agreement": agreement,
        "cohens_kappa": kappa,
        "confusion_matrix": matrix,
        "paired_ids": paired_ids,
    }
