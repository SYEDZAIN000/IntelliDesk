"""Controlled RAG ablation runner (`python -m eval.ablation`)."""

import argparse
import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

from backend.config import DEFAULT_OLLAMA_EMBED_MODEL, OLLAMA_BASE_URL, OLLAMA_MODEL
from eval.metrics import (
    VALID_JUDGE_VERDICTS,
    build_answer_context,
    compute_curated_fact_match,
    detect_refusal,
    generate_grounded_answer,
    judge_reference_based,
    rerank_chunks_by_keyword_overlap,
    summarize_latencies,
    wilson_interval,
)
from eval.run import (
    GOLDEN_QA_PATH,
    PDF_DIR,
    RESULTS_DIR,
    _ensure_sample_pdfs,
    _evaluate_single_embedder,
    _format_ci,
    _format_router_latency_pair,
    _release_ollama_chat_model,
    _release_ollama_model,
    check_ollama_available,
    is_ollama_model_available,
)

ABLATION_CACHE_DIR = RESULTS_DIR / "ablation_cache"
DEFAULT_LARGE_MODEL = "qwen3:4b"
DEFAULT_LARGE_NUM_GPU = 16
DEFAULT_LARGE_TIMEOUT = 120.0
DEFAULT_PER_QUESTION_TIMEOUT = 120.0
DEFAULT_MIN_NET_GAIN = 4
DEFAULT_MAX_CONSECUTIVE_TIMEOUTS = 3
DEFAULT_MAX_TOTAL_TIMEOUTS = 5

_ABLATION_REF_SYSTEM_PROMPT = (
    "Answer the user question concisely using the retrieved <retrieved_document> excerpts "
    "as reference text.\n"
    "Quote exact values, numbers, identifiers, and phrases from the excerpts whenever they "
    "answer the question.\n"
    'Say "not found" only if the excerpts truly lack the information needed to answer.'
)

_ABLATION_FEW_SHOT_MESSAGES: tuple[dict[str, str], ...] = (
    {
        "role": "user",
        "content": (
            '<retrieved_document index="0" source="widget_cache_spec.pdf">\n'
            "WidgetCache nodes store ephemeral session entries with a default TTL of 45 seconds "
            "and replicate writes to backup port 9443 over mTLS.\n"
            "</retrieved_document>\n\n"
            "Question: What default TTL and backup port does WidgetCache configure?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            'WidgetCache configures a default TTL of "45 seconds" and replicates writes '
            'to backup port "9443" over mTLS.'
        ),
    },
    {
        "role": "user",
        "content": (
            '<retrieved_document index="0" source="widget_cache_spec.pdf">\n'
            "WidgetCache nodes store ephemeral session entries with a default TTL of 45 seconds "
            "and replicate writes to backup port 9443 over mTLS.\n"
            "</retrieved_document>\n\n"
            "Question: Which cloud storage bucket holds WidgetCache cold backups?"
        ),
    },
    {
        "role": "assistant",
        "content": "not found",
    },
)

DEFAULT_VARIANT_ORDER: tuple[str, ...] = (
    "A_baseline",
    "A2_baseline_repeat",
    "B_ref_prompt",
    "C_ref_prompt_few_shot",
    "D_top_k_3",
    "E_top_k_3_rerank",
    "F_larger_model_gpu",
    "G_think_true",
    "H_ref_prompt_few_shot_think",
    "I_cascade_c_to_think",
)

_VARIANT_ALIASES: dict[str, str] = {
    "A": "A_baseline",
    "A2": "A2_baseline_repeat",
    "B": "B_ref_prompt",
    "C": "C_ref_prompt_few_shot",
    "D": "D_top_k_3",
    "E": "E_top_k_3_rerank",
    "F": "F_larger_model_gpu",
    "G": "G_think_true",
    "H": "H_ref_prompt_few_shot_think",
    "I": "I_cascade_c_to_think",
}


def parse_variant_ids(raw_variants: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """Parse space- or comma-separated variant letters/IDs while preserving order."""
    if not raw_variants:
        return DEFAULT_VARIANT_ORDER
    resolved: list[str] = []
    seen: set[str] = set()
    for token in raw_variants:
        for part in str(token).split(","):
            cleaned = part.strip()
            if not cleaned:
                continue
            canonical = _VARIANT_ALIASES.get(cleaned.upper(), cleaned)
            if canonical not in seen:
                seen.add(canonical)
                resolved.append(canonical)
    return tuple(resolved)


@dataclass(frozen=True)
class VariantSpec:
    """Configuration of a single ablation variant."""

    variant_id: str
    description: str
    complexity_rank: int
    answer_model: str
    top_k: int = 5
    rerank_pool_k: int = 5
    use_rerank: bool = False
    system_prompt: str | None = None
    few_shot_messages: tuple[dict[str, str], ...] = ()
    include_untrusted_preamble: bool = True
    think: bool | None = False
    num_gpu: int | None = None
    timeout: float = DEFAULT_PER_QUESTION_TIMEOUT
    cascade_retry_think: bool = False


def build_ablation_variants(
    *,
    base_model: str = OLLAMA_MODEL,
    large_model: str = DEFAULT_LARGE_MODEL,
    large_num_gpu: int = DEFAULT_LARGE_NUM_GPU,
    large_timeout: float = DEFAULT_LARGE_TIMEOUT,
    variant_ids: tuple[str, ...] = DEFAULT_VARIANT_ORDER,
) -> list[VariantSpec]:
    """Build ordered VariantSpec definitions for the requested ablation variants."""
    catalog: dict[str, VariantSpec] = {
        "A_baseline": VariantSpec(
            variant_id="A_baseline",
            description=f"Baseline (current prompt, top_k=5, {base_model})",
            complexity_rank=0,
            answer_model=base_model,
        ),
        "A2_baseline_repeat": VariantSpec(
            variant_id="A2_baseline_repeat",
            description=f"Baseline repeat for run-to-run noise estimate ({base_model})",
            complexity_rank=0,
            answer_model=base_model,
        ),
        "B_ref_prompt": VariantSpec(
            variant_id="B_ref_prompt",
            description="Reference prompt + <retrieved_document> tags without untrusted preamble",
            complexity_rank=1,
            answer_model=base_model,
            system_prompt=_ABLATION_REF_SYSTEM_PROMPT,
            include_untrusted_preamble=False,
        ),
        "C_ref_prompt_few_shot": VariantSpec(
            variant_id="C_ref_prompt_few_shot",
            description="Variant B + 2 synthetic widget_cache_spec worked examples",
            complexity_rank=2,
            answer_model=base_model,
            system_prompt=_ABLATION_REF_SYSTEM_PROMPT,
            few_shot_messages=_ABLATION_FEW_SHOT_MESSAGES,
            include_untrusted_preamble=False,
        ),
        "D_top_k_3": VariantSpec(
            variant_id="D_top_k_3",
            description="Baseline A with top_k=3",
            complexity_rank=1,
            answer_model=base_model,
            top_k=3,
        ),
        "E_top_k_3_rerank": VariantSpec(
            variant_id="E_top_k_3_rerank",
            description="Baseline A with top_k=3 + question keyword-overlap reranking",
            complexity_rank=2,
            answer_model=base_model,
            top_k=3,
            rerank_pool_k=5,
            use_rerank=True,
        ),
        "F_larger_model_gpu": VariantSpec(
            variant_id="F_larger_model_gpu",
            description=f"Baseline A with {large_model} (num_gpu={large_num_gpu})",
            complexity_rank=4,
            answer_model=large_model,
            num_gpu=large_num_gpu,
            timeout=large_timeout,
        ),
        "G_think_true": VariantSpec(
            variant_id="G_think_true",
            description=f"Baseline A with think=True for answer step ({base_model})",
            complexity_rank=3,
            answer_model=base_model,
            think=True,
            timeout=120.0,
        ),
        "H_ref_prompt_few_shot_think": VariantSpec(
            variant_id="H_ref_prompt_few_shot_think",
            description="Variant C (ref prompt + 2 few-shot) + think=True",
            complexity_rank=3,
            answer_model=base_model,
            system_prompt=_ABLATION_REF_SYSTEM_PROMPT,
            few_shot_messages=_ABLATION_FEW_SHOT_MESSAGES,
            include_untrusted_preamble=False,
            think=True,
            timeout=120.0,
        ),
        "I_cascade_c_to_think": VariantSpec(
            variant_id="I_cascade_c_to_think",
            description=(
                "Cascade: C (think=False), retry once with think=True (C prompt) on refusal"
            ),
            complexity_rank=4,
            answer_model=base_model,
            system_prompt=_ABLATION_REF_SYSTEM_PROMPT,
            few_shot_messages=_ABLATION_FEW_SHOT_MESSAGES,
            include_untrusted_preamble=False,
            think=False,
            timeout=120.0,
            cascade_retry_think=True,
        ),
    }

    specs: list[VariantSpec] = []
    for vid in variant_ids:
        canonical = _VARIANT_ALIASES.get(vid.upper(), vid)
        if canonical not in catalog:
            raise ValueError(f"Unknown variant id: {vid!r}")
        specs.append(catalog[canonical])
    return specs


def _variant_config_sig(
    spec: VariantSpec,
    *,
    embedder_key: str,
    embed_model: str,
    judge_model: str,
) -> str:
    payload: dict[str, Any] = {
        "variant_id": spec.variant_id,
        "embedder_key": embedder_key,
        "embed_model": embed_model,
        "judge_model": judge_model,
        "answer_model": spec.answer_model,
        "top_k": spec.top_k,
        "rerank_pool_k": spec.rerank_pool_k,
        "use_rerank": spec.use_rerank,
        "system_prompt": spec.system_prompt,
        "few_shot_messages": list(spec.few_shot_messages),
        "include_untrusted_preamble": spec.include_untrusted_preamble,
        "think": spec.think,
        "num_gpu": spec.num_gpu,
    }
    # Preserve identical signatures for A-G caches; only distinguish cascade variants.
    if spec.cascade_retry_think:
        payload["cascade_retry_think"] = True
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _select_chunks_for_question(
    spec: VariantSpec,
    question: str,
    raw_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if spec.use_rerank:
        pool = raw_chunks[: spec.rerank_pool_k]
        return rerank_chunks_by_keyword_overlap(question, pool, top_k=spec.top_k)
    return list(raw_chunks[: spec.top_k])


def _load_cached_record(
    cache_file: Path,
    *,
    expected_sig: str,
    use_cache: bool,
) -> dict[str, Any] | None:
    if not use_cache or not cache_file.exists():
        return None
    try:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cached, dict):
        return None
    if cached.get("config_sig") != expected_sig or cached.get("completed") is not True:
        return None
    return cached


def _write_cached_record(cache_file: Path, record: dict[str, Any]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


async def _generate_answer_step(
    *,
    spec: VariantSpec,
    item: dict[str, Any],
    chunks: list[dict[str, Any]],
    retrieval_ms: float,
    ollama_url: str,
    per_question_timeout: float,
) -> tuple[str, float]:
    answer_context = build_answer_context(
        chunks,
        include_untrusted_preamble=spec.include_untrusted_preamble,
    )
    req_timeout = max(spec.timeout, per_question_timeout)
    few_shot_list = list(spec.few_shot_messages) if spec.few_shot_messages else None

    async def _call_once() -> tuple[str, float]:
        t0 = time.perf_counter()
        answer_text = await generate_grounded_answer(
            str(item["question"]),
            chunks,
            context=answer_context,
            answer_model=spec.answer_model,
            ollama_url=ollama_url,
            answer_provider="ollama",
            think=spec.think,
            system_prompt=spec.system_prompt,
            few_shot_messages=few_shot_list,
            num_gpu=spec.num_gpu,
            timeout=req_timeout,
        )
        return answer_text, retrieval_ms + (time.perf_counter() - t0) * 1000.0

    for attempt in range(2):
        try:
            return await asyncio.wait_for(_call_once(), timeout=req_timeout + 30.0)
        except TimeoutError as exc:
            raise TimeoutError(f"answer_timeout_after_{req_timeout}s") from exc
        except (HTTPException, httpx.HTTPError, ValueError) as exc:
            msg = str(exc.detail if isinstance(exc, HTTPException) else exc)
            is_transient = isinstance(exc, ValueError) or (
                isinstance(exc, HTTPException) and "empty response" in msg.lower()
            )
            if is_transient and attempt == 0:
                continue
            raise
    raise RuntimeError("Unreachable answer step state")


async def _judge_answer_step(
    *,
    item: dict[str, Any],
    answer: str,
    judge_model: str,
    ollama_url: str,
    per_question_timeout: float,
) -> tuple[dict[str, Any], str | None]:
    if item.get("difficulty") == "unanswerable":
        return {"verdict": None, "score": None, "reason": "unanswerable"}, None

    for attempt in range(2):
        try:
            verdict = await asyncio.wait_for(
                judge_reference_based(
                    str(item["question"]),
                    str(item["expected_answer"]),
                    answer,
                    judge_model=judge_model,
                    ollama_url=ollama_url,
                ),
                timeout=per_question_timeout + 30.0,
            )
            return verdict, None
        except TimeoutError as exc:
            if attempt == 0:
                continue
            raise TimeoutError(f"judge_timeout_after_{per_question_timeout}s") from exc
        except (HTTPException, httpx.HTTPError, ValueError) as exc:
            msg = str(exc.detail if isinstance(exc, HTTPException) else exc)
            is_transient = isinstance(exc, ValueError) or (
                isinstance(exc, HTTPException) and "empty response" in msg.lower()
            )
            if is_transient and attempt == 0:
                continue
            if is_transient:
                return {"verdict": None, "score": None, "reason": f"transient_error: {msg}"}, None
            raise
    raise RuntimeError("Unreachable judge step state")


def _build_question_record(
    *,
    item: dict[str, Any],
    answer: str,
    verdict: dict[str, Any],
    e2e_ms: float | None,
    config_sig: str,
    timed_out: bool = False,
    error: str | None = None,
    escalated: bool = False,
    stage1_answer: str | None = None,
    stage1_is_refusal: bool | None = None,
    stage1_det_correct: bool | None = None,
    stage1_non_refusal_incorrect: bool | None = None,
    stage1_e2e_ms: float | None = None,
    stage2_retry_ms: float | None = None,
) -> dict[str, Any]:
    qid = str(item["id"])
    difficulty = str(item.get("difficulty", "easy"))
    refusal_check = (
        {"is_refusal": False, "matched_pattern": None}
        if timed_out
        else detect_refusal(answer)
    )
    is_refusal = bool(refusal_check["is_refusal"])

    cascade_fields: dict[str, Any] = {}
    if escalated or stage1_is_refusal is not None:
        cascade_fields = {
            "escalated": escalated,
            "stage1_answer": stage1_answer,
            "stage1_is_refusal": stage1_is_refusal,
            "stage1_det_correct": stage1_det_correct,
            "stage1_non_refusal_incorrect": stage1_non_refusal_incorrect,
            "stage1_e2e_ms": stage1_e2e_ms,
            "stage2_retry_ms": stage2_retry_ms,
        }

    if difficulty == "unanswerable":
        abstained = (not timed_out) and is_refusal
        hallucinated = (not timed_out) and (not abstained)
        return {
            "completed": not timed_out,
            "timed_out": timed_out,
            "config_sig": config_sig,
            "id": qid,
            "difficulty": difficulty,
            "question": item["question"],
            "generated_answer": answer,
            "refusal_check": refusal_check,
            "is_refusal": is_refusal,
            "abstained": abstained,
            "hallucinated": hallucinated,
            "e2e_ms": round(e2e_ms, 3) if e2e_ms is not None else None,
            "error": error,
            **cascade_fields,
        }

    required_facts = item.get("required_facts") or []
    curated_check = compute_curated_fact_match(answer, required_facts)
    det_correct = bool((not timed_out) and (not is_refusal) and curated_check["all_facts_present"])
    return {
        "completed": not timed_out,
        "timed_out": timed_out,
        "config_sig": config_sig,
        "id": qid,
        "difficulty": difficulty,
        "question": item["question"],
        "expected_answer": item["expected_answer"],
        "required_facts": curated_check["required_facts"],
        "generated_answer": answer,
        "refusal_check": refusal_check,
        "is_refusal": is_refusal,
        "fact_check": curated_check,
        "det_correct": det_correct,
        "judge": verdict,
        "e2e_ms": round(e2e_ms, 3) if e2e_ms is not None else None,
        "error": error,
        **cascade_fields,
    }


async def _evaluate_single_question(
    *,
    spec: VariantSpec,
    item: dict[str, Any],
    chunks: list[dict[str, Any]],
    retrieval_ms: float,
    judge_model: str,
    ollama_url: str,
    config_sig: str,
    per_question_timeout: float,
) -> dict[str, Any]:
    """Run answer generation (with optional refusal-triggered cascade) + reference judge."""
    stage1_answer, stage1_e2e_ms = await _generate_answer_step(
        spec=spec,
        item=item,
        chunks=chunks,
        retrieval_ms=retrieval_ms,
        ollama_url=ollama_url,
        per_question_timeout=per_question_timeout,
    )

    escalated = False
    answer = stage1_answer
    e2e_ms = stage1_e2e_ms
    stage1_is_refusal: bool | None = None
    stage1_det_correct: bool | None = None
    stage1_non_refusal_incorrect: bool | None = None
    stage2_retry_ms: float | None = None

    if spec.cascade_retry_think:
        stage1_is_refusal = bool(detect_refusal(stage1_answer)["is_refusal"])
        if item.get("difficulty") != "unanswerable":
            stage1_curated = compute_curated_fact_match(
                stage1_answer, item.get("required_facts") or []
            )
            stage1_det_correct = bool(
                (not stage1_is_refusal) and stage1_curated["all_facts_present"]
            )
            stage1_non_refusal_incorrect = bool(
                (not stage1_is_refusal) and (not stage1_curated["all_facts_present"])
            )
        if stage1_is_refusal:
            escalated = True
            retry_spec = replace(spec, think=True)
            stage2_answer, retry_ms = await _generate_answer_step(
                spec=retry_spec,
                item=item,
                chunks=chunks,
                retrieval_ms=0.0,
                ollama_url=ollama_url,
                per_question_timeout=per_question_timeout,
            )
            answer = stage2_answer
            e2e_ms = stage1_e2e_ms + retry_ms
            stage2_retry_ms = round(retry_ms, 3)
        else:
            stage2_retry_ms = 0.0

    verdict, err = await _judge_answer_step(
        item=item,
        answer=answer,
        judge_model=judge_model,
        ollama_url=ollama_url,
        per_question_timeout=per_question_timeout,
    )
    return _build_question_record(
        item=item,
        answer=answer,
        verdict=verdict,
        e2e_ms=e2e_ms,
        config_sig=config_sig,
        error=err,
        escalated=escalated,
        stage1_answer=stage1_answer if spec.cascade_retry_think else None,
        stage1_is_refusal=stage1_is_refusal,
        stage1_det_correct=stage1_det_correct,
        stage1_non_refusal_incorrect=stage1_non_refusal_incorrect,
        stage1_e2e_ms=round(stage1_e2e_ms, 3) if spec.cascade_retry_think else None,
        stage2_retry_ms=stage2_retry_ms,
    )


def _summarize_variant_split(
    *,
    spec: VariantSpec,
    answerable_records: list[dict[str, Any]],
    unanswerable_records: list[dict[str, Any]],
    status: str,
    error: str | None = None,
) -> dict[str, Any]:
    """Aggregate deterministic selection accuracy, refusal rate, abstention, and latencies."""
    n_ans = len(answerable_records)
    det_correct_count = sum(1 for r in answerable_records if r.get("det_correct"))
    refusal_count = sum(1 for r in answerable_records if r.get("is_refusal"))
    verdict_counts: dict[str, int] = {v: 0 for v in VALID_JUDGE_VERDICTS}
    for r in answerable_records:
        v = (r.get("judge") or {}).get("verdict")
        if v in verdict_counts:
            verdict_counts[str(v)] += 1
    judged_n = sum(verdict_counts.values())

    n_unans = len(unanswerable_records)
    abstained_count = sum(1 for r in unanswerable_records if r.get("abstained"))
    hallucination_count = sum(1 for r in unanswerable_records if r.get("hallucinated"))
    timeout_count = sum(
        1 for r in [*answerable_records, *unanswerable_records] if r.get("timed_out")
    )

    latencies = [
        float(r["e2e_ms"])
        for r in [*answerable_records, *unanswerable_records]
        if r.get("e2e_ms") is not None
    ]

    det_acc = round(det_correct_count / n_ans, 4) if n_ans else None
    det_ci = wilson_interval(det_correct_count, n_ans) if n_ans else None
    ref_rate = round(refusal_count / n_ans, 4) if n_ans else None
    ref_ci = wilson_interval(refusal_count, n_ans) if n_ans else None
    judge_acc = round(verdict_counts["correct"] / n_ans, 4) if (n_ans and judged_n) else None
    judge_ci = wilson_interval(verdict_counts["correct"], n_ans) if (n_ans and judged_n) else None

    abs_acc = round(abstained_count / n_unans, 4) if n_unans else None
    abs_ci = wilson_interval(abstained_count, n_unans) if n_unans else None
    hall_rate = round(hallucination_count / n_unans, 4) if n_unans else None
    hall_ci = wilson_interval(hallucination_count, n_unans) if n_unans else None

    total_n = n_ans + n_unans
    esc_hard = sum(1 for r in answerable_records if r.get("escalated"))
    esc_unans = sum(1 for r in unanswerable_records if r.get("escalated"))
    esc_total = esc_hard + esc_unans
    esc_rescues = sum(
        1 for r in answerable_records if r.get("escalated") and r.get("det_correct")
    )
    stage1_non_ref_inc = sum(
        1 for r in answerable_records if r.get("stage1_non_refusal_incorrect")
    )

    out: dict[str, Any] = {
        "variant_id": spec.variant_id,
        "description": spec.description,
        "complexity_rank": spec.complexity_rank,
        "answer_model": spec.answer_model,
        "top_k": spec.top_k,
        "use_rerank": spec.use_rerank,
        "include_untrusted_preamble": spec.include_untrusted_preamble,
        "has_few_shot": bool(spec.few_shot_messages),
        "think": spec.think,
        "cascade_retry_think": spec.cascade_retry_think,
        "num_gpu": spec.num_gpu,
        "status": status,
        "num_answerable": n_ans,
        "det_correct_count": det_correct_count if n_ans else None,
        "headline_accuracy": det_acc,
        "headline_accuracy_ci95": [det_ci[0], det_ci[1]] if det_ci else None,
        "refusal_count": refusal_count if n_ans else None,
        "refusal_rate": ref_rate,
        "refusal_ci95": [ref_ci[0], ref_ci[1]] if ref_ci else None,
        "judge_correct_count": verdict_counts["correct"] if judged_n else None,
        "judge_accuracy": judge_acc,
        "judge_accuracy_ci95": [judge_ci[0], judge_ci[1]] if judge_ci else None,
        "judge_verdict_counts": verdict_counts if judged_n else None,
        "num_unanswerable": n_unans,
        "abstention_count": abstained_count if n_unans else None,
        "abstention_accuracy": abs_acc,
        "abstention_ci95": [abs_ci[0], abs_ci[1]] if abs_ci else None,
        "hallucination_count": hallucination_count if n_unans else None,
        "hallucination_rate": hall_rate,
        "hallucination_ci95": [hall_ci[0], hall_ci[1]] if hall_ci else None,
        "escalation_count_hard": esc_hard if spec.cascade_retry_think else None,
        "escalation_rate_hard": (
            round(esc_hard / n_ans, 4) if (spec.cascade_retry_think and n_ans) else None
        ),
        "escalation_count_unans": esc_unans if spec.cascade_retry_think else None,
        "escalation_rate_unans": (
            round(esc_unans / n_unans, 4) if (spec.cascade_retry_think and n_unans) else None
        ),
        "escalation_count": esc_total if spec.cascade_retry_think else None,
        "escalation_rate": (
            round(esc_total / total_n, 4) if (spec.cascade_retry_think and total_n) else None
        ),
        "escalation_rescues": esc_rescues if spec.cascade_retry_think else None,
        "stage1_non_refusal_incorrect_count": (
            stage1_non_ref_inc if spec.cascade_retry_think else None
        ),
        "timeout_count": timeout_count,
        "latency_ms": summarize_latencies(latencies),
        "answerable_records": answerable_records,
        "unanswerable_records": unanswerable_records,
    }
    if error:
        out["error"] = error
    return out


async def _is_single_question_timeout(exc: Exception, ollama_url: str) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, HTTPException) and exc.status_code == 503:
        alive, _ = await check_ollama_available(ollama_url, timeout=5.0)
        return alive
    return False


async def _run_variant_on_items(
    *,
    spec: VariantSpec,
    answerable_items: list[dict[str, Any]],
    unanswerable_items: list[dict[str, Any]],
    chunks_by_qid: dict[str, list[dict[str, Any]]],
    retrieval_ms_by_qid: dict[str, float],
    embedder_key: str,
    embed_model: str,
    judge_model: str,
    ollama_url: str,
    ollama_available: bool,
    available_models: list[str],
    cache_dir: Path,
    use_cache: bool,
    per_question_timeout: float,
    max_consecutive_timeouts: int = DEFAULT_MAX_CONSECUTIVE_TIMEOUTS,
    max_total_timeouts: int = DEFAULT_MAX_TOTAL_TIMEOUTS,
    run_f: bool = False,
) -> dict[str, Any]:
    """Evaluate one variant on its assigned items with per-question caching and resume."""
    if spec.variant_id == "F_larger_model_gpu" and not run_f:
        return _summarize_variant_split(
            spec=spec,
            answerable_records=[],
            unanswerable_records=[],
            status="skipped_prior_timeout_non_result",
            error="Prior ablation timed out on partial GPU offload (>120s/question).",
        )
    if not ollama_available:
        return _summarize_variant_split(
            spec=spec,
            answerable_records=[],
            unanswerable_records=[],
            status="skipped_ollama_unavailable",
        )
    if not is_ollama_model_available(spec.answer_model, available_models):
        return _summarize_variant_split(
            spec=spec,
            answerable_records=[],
            unanswerable_records=[],
            status="skipped_model_unavailable",
            error=f"Model {spec.answer_model} not pulled in Ollama.",
        )

    config_sig = _variant_config_sig(
        spec,
        embedder_key=embedder_key,
        embed_model=embed_model,
        judge_model=judge_model,
    )
    variant_cache_dir = cache_dir / spec.variant_id
    answerable_records: list[dict[str, Any]] = []
    unanswerable_records: list[dict[str, Any]] = []

    all_items = [*answerable_items, *unanswerable_items]
    status = "completed"
    err_msg: str | None = None
    consecutive_timeouts = 0
    total_timeouts = 0

    def _append_record(item: dict[str, Any], rec: dict[str, Any]) -> None:
        if item.get("difficulty") == "unanswerable":
            unanswerable_records.append(rec)
        else:
            answerable_records.append(rec)

    if spec.answer_model == judge_model:
        for item in all_items:
            qid = str(item["id"])
            cache_file = variant_cache_dir / f"{qid}.json"
            cached = _load_cached_record(cache_file, expected_sig=config_sig, use_cache=use_cache)
            if cached is not None:
                record = dict(cached)
                record["from_cache"] = True
                consecutive_timeouts = 0
                _append_record(item, record)
                continue

            raw_chunks = chunks_by_qid.get(qid, [])
            selected_chunks = _select_chunks_for_question(spec, str(item["question"]), raw_chunks)
            try:
                record = await _evaluate_single_question(
                    spec=spec,
                    item=item,
                    chunks=selected_chunks,
                    retrieval_ms=retrieval_ms_by_qid.get(qid, 0.0),
                    judge_model=judge_model,
                    ollama_url=ollama_url,
                    config_sig=config_sig,
                    per_question_timeout=per_question_timeout,
                )
            except (HTTPException, httpx.HTTPError, ValueError, TimeoutError) as exc:
                msg = str(exc.detail if isinstance(exc, HTTPException) else exc)
                if await _is_single_question_timeout(exc, ollama_url):
                    consecutive_timeouts += 1
                    total_timeouts += 1
                    record = _build_question_record(
                        item=item,
                        answer="",
                        verdict={"verdict": None, "score": None, "reason": f"timeout: {msg}"},
                        e2e_ms=None,
                        config_sig=config_sig,
                        timed_out=True,
                        error=f"timeout: {msg}",
                    )
                    record["from_cache"] = False
                    _append_record(item, record)
                    if (
                        consecutive_timeouts >= max_consecutive_timeouts
                        or total_timeouts >= max_total_timeouts
                    ):
                        status = "failed_ollama_timeout"
                        err_msg = (
                            f"{qid}: aborted after {total_timeouts} timeout(s) "
                            f"({consecutive_timeouts} consecutive): {msg}"
                        )
                        break
                    continue
                status = "failed_ollama_error"
                err_msg = f"{qid}: {msg}"
                break

            consecutive_timeouts = 0
            _write_cached_record(cache_file, record)
            record["from_cache"] = False
            _append_record(item, record)
    else:
        # Two-pass execution avoids swapping large vs small models on every question.
        pending_judge: list[tuple[dict[str, Any], str, float]] = []
        for item in all_items:
            qid = str(item["id"])
            cache_file = variant_cache_dir / f"{qid}.json"
            cached = _load_cached_record(cache_file, expected_sig=config_sig, use_cache=use_cache)
            if cached is not None:
                record = dict(cached)
                record["from_cache"] = True
                consecutive_timeouts = 0
                _append_record(item, record)
                continue

            ans_cache_file = variant_cache_dir / f"{qid}.answer.json"
            ans_cached = (
                json.loads(ans_cache_file.read_text(encoding="utf-8"))
                if use_cache and ans_cache_file.exists()
                else None
            )
            if (
                isinstance(ans_cached, dict)
                and ans_cached.get("config_sig") == config_sig
                and isinstance(ans_cached.get("generated_answer"), str)
            ):
                answer = ans_cached["generated_answer"]
                e2e_ms = float(ans_cached.get("e2e_ms") or 0.0)
                consecutive_timeouts = 0
            else:
                raw_chunks = chunks_by_qid.get(qid, [])
                selected_chunks = _select_chunks_for_question(
                    spec, str(item["question"]), raw_chunks
                )
                try:
                    answer, e2e_ms = await _generate_answer_step(
                        spec=spec,
                        item=item,
                        chunks=selected_chunks,
                        retrieval_ms=retrieval_ms_by_qid.get(qid, 0.0),
                        ollama_url=ollama_url,
                        per_question_timeout=per_question_timeout,
                    )
                except (HTTPException, httpx.HTTPError, ValueError, TimeoutError) as exc:
                    msg = str(exc.detail if isinstance(exc, HTTPException) else exc)
                    if await _is_single_question_timeout(exc, ollama_url):
                        consecutive_timeouts += 1
                        total_timeouts += 1
                        timeout_rec = _build_question_record(
                            item=item,
                            answer="",
                            verdict={"verdict": None, "score": None, "reason": f"timeout: {msg}"},
                            e2e_ms=None,
                            config_sig=config_sig,
                            timed_out=True,
                            error=f"timeout: {msg}",
                        )
                        timeout_rec["from_cache"] = False
                        _append_record(item, timeout_rec)
                        if (
                            consecutive_timeouts >= max_consecutive_timeouts
                            or total_timeouts >= max_total_timeouts
                        ):
                            status = "failed_ollama_timeout"
                            err_msg = (
                                f"{qid}: aborted after {total_timeouts} timeout(s) "
                                f"({consecutive_timeouts} consecutive): {msg}"
                            )
                            break
                        continue
                    status = "failed_ollama_error"
                    err_msg = f"{qid}: {msg}"
                    break
                consecutive_timeouts = 0
                _write_cached_record(
                    ans_cache_file,
                    {"config_sig": config_sig, "generated_answer": answer, "e2e_ms": e2e_ms},
                )
            pending_judge.append((item, answer, e2e_ms))

        await _release_ollama_chat_model(ollama_url, spec.answer_model)
        if status == "completed":
            for item, answer, e2e_ms in pending_judge:
                qid = str(item["id"])
                try:
                    verdict, err = await _judge_answer_step(
                        item=item,
                        answer=answer,
                        judge_model=judge_model,
                        ollama_url=ollama_url,
                        per_question_timeout=per_question_timeout,
                    )
                except (HTTPException, httpx.HTTPError, ValueError, TimeoutError) as exc:
                    msg = str(exc.detail if isinstance(exc, HTTPException) else exc)
                    status = "failed_ollama_error"
                    err_msg = f"{qid}: {msg}"
                    break
                record = _build_question_record(
                    item=item,
                    answer=answer,
                    verdict=verdict,
                    e2e_ms=e2e_ms,
                    config_sig=config_sig,
                    error=err,
                )
                _write_cached_record(variant_cache_dir / f"{qid}.json", record)
                record["from_cache"] = False
                _append_record(item, record)

    await _release_ollama_chat_model(ollama_url, spec.answer_model)
    if judge_model != spec.answer_model:
        await _release_ollama_chat_model(ollama_url, judge_model)

    rep = _summarize_variant_split(
        spec=spec,
        answerable_records=answerable_records,
        unanswerable_records=unanswerable_records,
        status=status,
        error=err_msg,
    )
    print(
        f"[ablation] {spec.variant_id}: status={rep['status']} "
        f"det={rep['det_correct_count']}/{rep['num_answerable']} "
        f"ref={rep['refusal_count']} hal={rep['hallucination_count']}/{rep['num_unanswerable']} "
        f"to={rep['timeout_count']}",
        flush=True,
    )
    return rep


def compute_paired_comparison(
    baseline_rep: dict[str, Any],
    candidate_rep: dict[str, Any],
) -> dict[str, Any]:
    """Compute paired wins (fixed) and losses (broke) on deterministic selection metric."""
    base_map = {r["id"]: bool(r.get("det_correct")) for r in baseline_rep["answerable_records"]}
    cand_map = {r["id"]: bool(r.get("det_correct")) for r in candidate_rep["answerable_records"]}
    shared_ids = sorted(set(base_map) & set(cand_map))

    fixed_ids = [qid for qid in shared_ids if not base_map[qid] and cand_map[qid]]
    broke_ids = [qid for qid in shared_ids if base_map[qid] and not cand_map[qid]]
    both_pass = sum(1 for qid in shared_ids if base_map[qid] and cand_map[qid])
    both_fail = sum(1 for qid in shared_ids if not base_map[qid] and not cand_map[qid])

    return {
        "shared_questions": len(shared_ids),
        "fixed_count": len(fixed_ids),
        "broke_count": len(broke_ids),
        "net_gain": len(fixed_ids) - len(broke_ids),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "fixed_ids": fixed_ids,
        "broke_ids": broke_ids,
    }


def compute_baseline_noise_estimate(
    run1: dict[str, Any] | None,
    run2: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Measure run-to-run variance across repeated identical baseline runs."""
    if not run1 or not run2:
        return None
    if run1.get("status") != "completed" or run2.get("status") != "completed":
        return {"status": "unavailable"}

    paired = compute_paired_comparison(run1, run2)
    r1_correct = int(run1["det_correct_count"] or 0)
    r2_correct = int(run2["det_correct_count"] or 0)
    r1_ref = int(run1["refusal_count"] or 0)
    r2_ref = int(run2["refusal_count"] or 0)
    r1_hal = int(run1["hallucination_count"] or 0)
    r2_hal = int(run2["hallucination_count"] or 0)
    flips = paired["fixed_count"] + paired["broke_count"]
    return {
        "status": "completed",
        "shared_questions": paired["shared_questions"],
        "a_correct": r1_correct,
        "a2_correct": r2_correct,
        "det_correct_diff": r2_correct - r1_correct,
        "paired_flips": flips,
        "flip_ids": sorted([*paired["fixed_ids"], *paired["broke_ids"]]),
        "a_refusals": r1_ref,
        "a2_refusals": r2_ref,
        "refusal_diff": r2_ref - r1_ref,
        "a_hallucinations": r1_hal,
        "a2_hallucinations": r2_hal,
        "hallucination_diff": r2_hal - r1_hal,
    }


def select_winning_variant(
    dev_reports: dict[str, dict[str, Any]],
    paired_by_variant: dict[str, dict[str, Any]],
    *,
    baseline_id: str = "A_baseline",
    min_net_gain: int = DEFAULT_MIN_NET_GAIN,
) -> tuple[str, str]:
    """Select the simplest winning variant meeting hallucination guardrail and net_gain >= 4."""
    base = dev_reports.get(baseline_id)
    if not base or base.get("status") != "completed":
        first_ok = next(
            (vid for vid, rep in dev_reports.items() if rep.get("status") == "completed"),
            baseline_id,
        )
        return first_ok, "Baseline did not complete; falling back to first completed variant."

    base_hal = int(base.get("hallucination_count") or 0)
    qualifying: list[tuple[int, int, int, float, str]] = []
    for vid, rep in dev_reports.items():
        if vid in {baseline_id, "A2_baseline_repeat"}:
            continue
        if rep.get("status") != "completed":
            continue
        hal = int(rep.get("hallucination_count") or 0)
        net_gain = int((paired_by_variant.get(vid) or {}).get("net_gain") or 0)
        if hal <= base_hal and net_gain >= min_net_gain:
            p50 = float((rep.get("latency_ms") or {}).get("p50") or 0.0)
            qualifying.append(
                (
                    -int(rep.get("det_correct_count") or 0),
                    hal,
                    int(rep.get("complexity_rank") or 0),
                    p50,
                    vid,
                )
            )

    if not qualifying:
        return (
            baseline_id,
            f"No variant reached net_gain >= {min_net_gain} with hallucination_count <= "
            f"{base_hal}; retaining simplest baseline `{baseline_id}`.",
        )

    qualifying.sort()
    winner_id = qualifying[0][4]
    win_net = paired_by_variant[winner_id]["net_gain"]
    win_hal = dev_reports[winner_id]["hallucination_count"]
    return (
        winner_id,
        f"Selected `{winner_id}` (net_gain={win_net:+d} >= {min_net_gain}, "
        f"hallucination_count={win_hal} <= {base_hal}).",
    )


def select_preregistered_cascade_or_think(
    dev_reports: dict[str, dict[str, Any]],
) -> tuple[str, str, dict[str, Any]]:
    """Apply pre-registered I-vs-G selection rule on 40 hard + 10 unanswerable dev split.

    Choose I_cascade_c_to_think over G_think_true iff:
      1. I.det_correct_count >= G.det_correct_count - 3 on 40 hard, AND
      2. I.latency_ms.p50 <= 0.50 * G.latency_ms.p50, AND
      3. I.hallucination_count <= 0 on 10 unanswerables.
    Otherwise keep G_think_true.
    """
    g_rep = dev_reports.get("G_think_true")
    i_rep = dev_reports.get("I_cascade_c_to_think")
    rule_text = (
        "Choose I over G iff det_correct(I) >= det_correct(G) - 3 on 40 hard AND "
        "p50(I) <= 0.50 * p50(G) AND hallucination_count(I) <= 0 on 10 unanswerables; "
        "otherwise keep G."
    )
    if (
        not g_rep
        or g_rep.get("status") != "completed"
        or not i_rep
        or i_rep.get("status") != "completed"
    ):
        winner = "G_think_true" if (g_rep and g_rep.get("status") == "completed") else (
            "I_cascade_c_to_think"
            if (i_rep and i_rep.get("status") == "completed")
            else "A_baseline"
        )
        return (
            winner,
            f"Fallback `{winner}` (G or I did not complete).",
            {"rule": rule_text, "status": "incomplete_comparison"},
        )

    g_correct = int(g_rep.get("det_correct_count") or 0)
    i_correct = int(i_rep.get("det_correct_count") or 0)
    correct_delta = i_correct - g_correct
    count_ok = correct_delta >= -3

    g_p50_raw = (g_rep.get("latency_ms") or {}).get("p50")
    i_p50_raw = (i_rep.get("latency_ms") or {}).get("p50")
    g_p50 = float(g_p50_raw) if g_p50_raw is not None else 0.0
    i_p50 = float(i_p50_raw) if i_p50_raw is not None else 0.0
    p50_ratio = round(i_p50 / g_p50, 4) if g_p50 > 0 else None
    p50_ok = (g_p50 > 0) and (i_p50 <= 0.5 * g_p50)

    i_hal = int(i_rep.get("hallucination_count") or 0)
    g_hal = int(g_rep.get("hallucination_count") or 0)
    hal_ok = i_hal <= 0

    choose_i = count_ok and p50_ok and hal_ok
    winner = "I_cascade_c_to_think" if choose_i else "G_think_true"
    details: dict[str, Any] = {
        "rule": rule_text,
        "status": "evaluated",
        "g_det_correct": g_correct,
        "i_det_correct": i_correct,
        "det_correct_delta": correct_delta,
        "count_within_3_passed": count_ok,
        "g_p50_ms": round(g_p50, 3),
        "i_p50_ms": round(i_p50, 3),
        "p50_ratio_vs_g": p50_ratio,
        "p50_le_half_passed": p50_ok,
        "g_hallucination_count": g_hal,
        "i_hallucination_count": i_hal,
        "hallucination_le_zero_passed": hal_ok,
        "selected": winner,
    }
    ratio_pct = f"{p50_ratio * 100:.1f}%" if p50_ratio is not None else "N/A"
    reason = (
        f"Pre-registered rule selected `{winner}`: "
        f"det_correct I={i_correct} vs G={g_correct} (delta={correct_delta:+d}, ok={count_ok}); "
        f"p50 I={i_p50:.1f}ms vs G={g_p50:.1f}ms (ratio={ratio_pct}, ok={p50_ok}); "
        f"hallucinations I={i_hal}/10 (ok={hal_ok})."
    )
    return winner, reason, details


def _format_ablation_row(rep: dict[str, Any]) -> str:
    vid = f"`{rep['variant_id']}`"
    status = rep["status"]
    n_ans = rep["num_answerable"]
    if status != "completed" or n_ans == 0:
        na = f"N/A ({status})"
        return f"| {vid} | {na} | {na} | {na} | {na} | {na} |"

    acc_str = (
        f"{rep['headline_accuracy']:.4f} {_format_ci(rep.get('headline_accuracy_ci95'))} "
        f"({rep['det_correct_count']}/{n_ans})"
    )
    ref_str = (
        f"{rep['refusal_rate']:.4f} {_format_ci(rep.get('refusal_ci95'))} "
        f"({rep['refusal_count']}/{n_ans})"
    )
    if rep["num_unanswerable"]:
        abs_str = (
            f"{rep['abstention_accuracy']:.4f} {_format_ci(rep.get('abstention_ci95'))} "
            f"({rep['abstention_count']}/{rep['num_unanswerable']})"
        )
        hal_str = f"{rep['hallucination_count']}/{rep['num_unanswerable']}"
    else:
        abs_str = "N/A (easy confirmation)"
        hal_str = "N/A"
    lat_str = _format_router_latency_pair(rep.get("latency_ms"), status)
    if rep.get("timeout_count"):
        lat_str = f"{lat_str} [{rep['timeout_count']} timed out]"
    return f"| {vid} | {acc_str} | {ref_str} | {abs_str} | {hal_str} | {lat_str} |"


def render_ablation_markdown(report: dict[str, Any]) -> str:
    """Render ablation dev comparison, latency details, cascade metrics, and confirmation."""
    dev_reports: dict[str, dict[str, Any]] = report["dev_variants"]
    paired = report["paired_vs_baseline"]
    noise = report.get("noise_estimate")
    winner_id = report["selected_variant"]
    rule_info = report.get("preregistered_rule")
    conf_base = report.get("confirmation_easy_baseline")
    conf_rep = report.get("confirmation_easy")
    base_combined = report.get("baseline_combined_all")
    combined_rep = report.get("winner_combined_all")

    lines = [
        f"# IntelliDesk Controlled Ablation Report ({report['timestamp']})",
        "",
        f"- **Embedder:** `{report['embedder']}` (`{report['embed_model']}`)",
        f"- **Judge Model (Secondary, Unvalidated):** `{report['judge_model']}`",
        "- **Dev Selection Split:** `40 hard` answerable + `10 unanswerable` (`N=10`)",
        "- **Selection Metric:** Deterministic `non-refusal AND all curated required_facts "
        f"present` (requires net gain >= `{report['min_net_gain']}` vs baseline with "
        "`hallucinations <= baseline`)",
        "- **Prior Timeout Non-Result:** `F_larger_model_gpu` (`skipped_prior_timeout_non_result`)",
        f"- **Selected Variant:** `{winner_id}` — {report['selection_reason']}",
    ]
    if rule_info:
        lines.append(f"- **Pre-Registered Selection Rule (`I` vs `G`):** {rule_info['rule']}")
        if rule_info.get("status") == "evaluated":
            ratio_pct = (
                f"{rule_info['p50_ratio_vs_g'] * 100:.1f}%"
                if rule_info.get("p50_ratio_vs_g") is not None
                else "N/A"
            )
            lines.extend(
                [
                    "- **Pre-Registered Rule Observed Values:** "
                    f"`I.det_correct={rule_info['i_det_correct']}/40` vs "
                    f"`G.det_correct={rule_info['g_det_correct']}/40` "
                    f"(delta `{rule_info['det_correct_delta']:+d}`, "
                    f"within_3=`{rule_info['count_within_3_passed']}`); "
                    f"`I.p50={rule_info['i_p50_ms']:.1f}ms` vs "
                    f"`G.p50={rule_info['g_p50_ms']:.1f}ms` "
                    f"(ratio `{ratio_pct}`, <=50%=`{rule_info['p50_le_half_passed']}`); "
                    f"`I.hallucinations={rule_info['i_hallucination_count']}/10` "
                    f"(<=0=`{rule_info['hallucination_le_zero_passed']}`)",
                ]
            )

    lines.extend(
        [
            "",
            "> **Metric Note:** `detect_refusal` was extended for this study to also match "
            'standalone `"not found"` phrasing. Compare variants strictly within this ablation '
            "run rather than against earlier runs. `golden_qa.json` and `eval/fixtures/` "
            "(including `final_test/`) were not modified.",
            "",
            "## Dev Ablation Comparison (40 Hard + 10 Unanswerable)",
            "",
            "| variant | headline accuracy (95% Wilson CI) | refusal rate | abstention accuracy | "
            "hallucination count | latency |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for rep in dev_reports.values():
        lines.append(_format_ablation_row(rep))

    latency_targets = (
        "C_ref_prompt_few_shot",
        "G_think_true",
        "H_ref_prompt_few_shot_think",
        "I_cascade_c_to_think",
    )
    present_lat = [vid for vid in latency_targets if vid in dev_reports]
    if present_lat:
        lines.extend(
            [
                "",
                "## Report-Only Latency Details (`Mean` and `p95` for `C`, `G`, `H`, `I`)",
                "",
                "_Report-only metrics; Mean and p95 are NOT part of the pre-registered rule._",
                "",
                "| variant | Mean Latency (ms) | Median `p50` (ms) | Tail `p95` (ms) | `n_used` |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for vid in present_lat:
            rep = dev_reports[vid]
            lat = rep.get("latency_ms") or {}
            mean_s = f"{lat['mean']:.1f}" if lat.get("mean") is not None else "N/A"
            p50_s = f"{lat['p50']:.1f}" if lat.get("p50") is not None else "N/A"
            p95_s = f"{lat['p95']:.1f}" if lat.get("p95") is not None else "N/A"
            n_u = lat.get("n_used", 0)
            lines.append(f"| `{vid}` | {mean_s} | {p50_s} | {p95_s} | {n_u} |")

    i_rep = dev_reports.get("I_cascade_c_to_think")
    if i_rep and i_rep.get("status") == "completed":
        total_dev = int(i_rep["num_answerable"]) + int(i_rep["num_unanswerable"])
        lines.extend(
            [
                "",
                "## Cascade Diagnostics (`I_cascade_c_to_think`)",
                "",
                f"- **Total Escalation Rate (`40 hard` + `10 unanswerable`):** "
                f"`{i_rep['escalation_rate']:.4f}` "
                f"({i_rep['escalation_count']}/{total_dev})",
                f"- **Hard Escalation Rate (`40 hard`):** "
                f"`{i_rep['escalation_rate_hard']:.4f}` "
                f"({i_rep['escalation_count_hard']}/{i_rep['num_answerable']})",
                f"- **Unanswerable Escalation Rate (`10 unans`):** "
                f"`{i_rep['escalation_rate_unans']:.4f}` "
                f"({i_rep['escalation_count_unans']}/{i_rep['num_unanswerable']})",
                f"- **Cascade Rescues on Hard (Stage 1 refused -> Stage 2 correct):** "
                f"`{i_rep['escalation_rescues']}`",
                f"- **Stage 1 Non-Refusal Incorrect on Hard (cascade cannot fix):** "
                f"`{i_rep['stage1_non_refusal_incorrect_count']}/{i_rep['num_answerable']}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Paired Wins/Losses vs Baseline, Hallucination 95% CI (`N=10`) & Secondary Judge",
            "",
            "| variant | Fixed (W) | Broke (L) | Net Gain | Hallucination Rate (95% CI, N=10) | "
            "Secondary Judge Accuracy (`C`/`I`/`R`) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for vid, rep in dev_reports.items():
        status = rep["status"]
        p = paired.get(vid) or {}
        if status != "completed":
            na = f"N/A ({status})"
            lines.append(f"| `{vid}` | {na} | {na} | {na} | {na} | {na} |")
            continue
        hal_rate_str = (
            f"{rep['hallucination_rate']:.4f} {_format_ci(rep.get('hallucination_ci95'))} "
            f"({rep['hallucination_count']}/10)"
            if rep["num_unanswerable"]
            else "N/A"
        )
        vc = rep.get("judge_verdict_counts") or {}
        judge_str = (
            f"{rep['judge_accuracy']:.4f} ({vc.get('correct', 0)}/{vc.get('incorrect', 0)}/"
            f"{vc.get('refusal', 0)})"
            if rep.get("judge_accuracy") is not None
            else "N/A"
        )
        net_val = p.get("net_gain", 0)
        lines.append(
            f"| `{vid}` | {p.get('fixed_count', 0)} | {p.get('broke_count', 0)} | "
            f"{net_val:+d} | {hal_rate_str} | {judge_str} |"
        )

    lines.extend(
        [
            "",
            "## Baseline Run-to-Run Noise Estimate (`A_baseline` vs `A2_baseline_repeat`)",
            "",
        ]
    )
    if noise and noise.get("status") == "completed":
        lines.extend(
            [
                f"- **40 Hard Deterministic Correct:** `A={noise['a_correct']}` vs "
                f"`A2={noise['a2_correct']}` (diff `{noise['det_correct_diff']:+d}`, "
                f"paired flips `{noise['paired_flips']}/{noise['shared_questions']}`, "
                f"ids={noise['flip_ids']})",
                f"- **40 Hard Refusals:** `A={noise['a_refusals']}` vs `A2={noise['a2_refusals']}` "
                f"(diff `{noise['refusal_diff']:+d}`)",
                f"- **10 Unanswerable Hallucinations:** `A={noise['a_hallucinations']}` vs "
                f"`A2={noise['a2_hallucinations']}` (diff `{noise['hallucination_diff']:+d}`)",
            ]
        )
    else:
        lines.append("_Unavailable (baseline runs did not both complete)._")

    lines.extend(["", "## Confirmation Result (Held-Out 30 Easy Questions)", ""])
    conf_rows = [row for row in (conf_base, conf_rep) if row is not None]
    if conf_rows:
        lines.extend(
            [
                "| variant | headline accuracy (95% Wilson CI) | refusal rate | "
                "abstention accuracy | hallucination count | latency |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in conf_rows:
            lines.append(_format_ablation_row(row))
        combined_rows = [row for row in (base_combined, combined_rep) if row is not None]
        if combined_rows:
            lines.extend(
                [
                    "",
                    "### Before vs After Combined Across 70 Answerable + 10 Unanswerable",
                    "",
                    "| variant | headline accuracy (95% Wilson CI) | refusal rate | "
                    "abstention accuracy | hallucination count | latency |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for row in combined_rows:
                lines.append(_format_ablation_row(row))
    else:
        lines.append("_Confirmation skipped (no completed variant)._")

    outlier_lines: list[str] = []
    status_lines: list[str] = []
    extra_reps: list[tuple[str, dict[str, Any]]] = [*dev_reports.items()]
    if conf_base:
        extra_reps.append(("confirmation_easy_baseline", conf_base))
    if conf_rep:
        extra_reps.append(("confirmation_easy_winner", conf_rep))
    for label, rep in extra_reps:
        lat = rep.get("latency_ms") or {}
        if lat.get("outlier_count"):
            vals = ", ".join(f"{v:.1f} ms" for v in lat["outliers_ms"])
            outlier_lines.append(f"- `{label}`: excluded {vals}")
        if rep.get("timeout_count") or rep.get("error"):
            err_detail = (
                rep.get("error")
                or f"{rep.get('timeout_count')} single-question timeout(s)"
            )
            status_lines.append(f"- `{label}` (`{rep.get('status')}`): {err_detail}")
    if outlier_lines:
        lines.extend(
            ["", "**Outlier Notice (`> 60 s` samples excluded from latency percentiles):**"]
        )
        lines.extend(outlier_lines)
    if status_lines:
        lines.extend(["", "**Variant Timeout / Error Notes:**"])
        lines.extend(status_lines)

    return "\n".join(lines) + "\n"


async def run_ablation(
    *,
    ollama_url: str = OLLAMA_BASE_URL,
    base_model: str = OLLAMA_MODEL,
    judge_model: str = OLLAMA_MODEL,
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    large_model: str = DEFAULT_LARGE_MODEL,
    large_num_gpu: int = DEFAULT_LARGE_NUM_GPU,
    large_timeout: float = DEFAULT_LARGE_TIMEOUT,
    variant_ids: tuple[str, ...] = DEFAULT_VARIANT_ORDER,
    min_net_gain: int = DEFAULT_MIN_NET_GAIN,
    per_question_timeout: float = DEFAULT_PER_QUESTION_TIMEOUT,
    run_f: bool = False,
    golden_path: Path = GOLDEN_QA_PATH,
    pdf_dir: Path = PDF_DIR,
    results_dir: Path = RESULTS_DIR,
    cache_dir: Path = ABLATION_CACHE_DIR,
    use_cache: bool = True,
    skip_llm: bool = False,
) -> tuple[dict[str, Any], Path, Path]:
    """Run controlled RAG ablation on 40 hard + 10 unanswerable, then confirm on 30 easy."""
    golden_items: list[dict[str, Any]] = json.loads(golden_path.read_text(encoding="utf-8"))
    easy_items = [x for x in golden_items if x.get("difficulty") == "easy"]
    hard_items = [x for x in golden_items if x.get("difficulty") == "hard"]
    unanswerable_items = [x for x in golden_items if x.get("difficulty") == "unanswerable"]
    pdf_paths = _ensure_sample_pdfs(pdf_dir)

    if skip_llm:
        ollama_available = False
        available_models: list[str] = []
    else:
        ollama_available, available_models = await check_ollama_available(ollama_url)

    use_ollama_embed = ollama_available and is_ollama_model_available(embed_model, available_models)
    embedder_key = "ollama" if use_ollama_embed else "hash"
    embed_label = embed_model if use_ollama_embed else "intellidesk_local_hash"

    # Retrieve candidate chunks (top_k=5) once across all 80 questions, then release embed VRAM.
    retrieval_rep, chunks_by_qid = _evaluate_single_embedder(
        embedder_key=embedder_key,
        embed_model=embed_label,
        ollama_url=ollama_url,
        pdf_paths=pdf_paths,
        golden_items=golden_items,
        top_k=5,
    )
    if golden_items and (
        retrieval_rep.get("status") == "skipped_ollama_error" or not chunks_by_qid
    ):
        raise RuntimeError(
            f"Ablation retrieval failed ({retrieval_rep.get('error') or 'empty chunks'}); "
            "aborting to avoid caching empty-context answers."
        )
    if use_ollama_embed:
        await _release_ollama_model(ollama_url, embed_model)
    retrieval_ms_by_qid = retrieval_rep.get("retrieval_ms_by_qid") or {}

    resolved_variant_ids = parse_variant_ids(variant_ids)
    specs = build_ablation_variants(
        base_model=base_model,
        large_model=large_model,
        large_num_gpu=large_num_gpu,
        large_timeout=large_timeout,
        variant_ids=resolved_variant_ids,
    )
    spec_map = {s.variant_id: s for s in specs}

    dev_reports: dict[str, dict[str, Any]] = {}
    for spec in specs:
        dev_reports[spec.variant_id] = await _run_variant_on_items(
            spec=spec,
            answerable_items=hard_items,
            unanswerable_items=unanswerable_items,
            chunks_by_qid=chunks_by_qid,
            retrieval_ms_by_qid=retrieval_ms_by_qid,
            embedder_key=embedder_key,
            embed_model=embed_label,
            judge_model=judge_model,
            ollama_url=ollama_url,
            ollama_available=ollama_available,
            available_models=available_models,
            cache_dir=cache_dir,
            use_cache=use_cache,
            per_question_timeout=per_question_timeout,
            run_f=run_f,
        )

    baseline_id = "A_baseline" if "A_baseline" in dev_reports else specs[0].variant_id
    baseline_rep = dev_reports[baseline_id]
    paired_vs_baseline = {
        vid: compute_paired_comparison(baseline_rep, rep) for vid, rep in dev_reports.items()
    }
    noise_estimate = compute_baseline_noise_estimate(
        dev_reports.get("A_baseline"),
        dev_reports.get("A2_baseline_repeat"),
    )

    preregistered_rule: dict[str, Any] | None = None
    if "G_think_true" in dev_reports and "I_cascade_c_to_think" in dev_reports:
        winner_id, selection_reason, preregistered_rule = select_preregistered_cascade_or_think(
            dev_reports
        )
    else:
        winner_id, selection_reason = select_winning_variant(
            dev_reports,
            paired_vs_baseline,
            baseline_id=baseline_id,
            min_net_gain=min_net_gain,
        )

    confirmation_easy_baseline: dict[str, Any] | None = None
    baseline_combined_all: dict[str, Any] | None = None
    base_spec = spec_map.get("A_baseline")
    if (
        base_spec is not None
        and dev_reports["A_baseline"].get("status") == "completed"
        and winner_id != "A_baseline"
    ):
        confirmation_easy_baseline = await _run_variant_on_items(
            spec=base_spec,
            answerable_items=easy_items,
            unanswerable_items=[],
            chunks_by_qid=chunks_by_qid,
            retrieval_ms_by_qid=retrieval_ms_by_qid,
            embedder_key=embedder_key,
            embed_model=embed_label,
            judge_model=judge_model,
            ollama_url=ollama_url,
            ollama_available=ollama_available,
            available_models=available_models,
            cache_dir=cache_dir,
            use_cache=use_cache,
            per_question_timeout=per_question_timeout,
            run_f=run_f,
        )
        if confirmation_easy_baseline.get("status") == "completed":
            base_dev = dev_reports["A_baseline"]
            baseline_combined_all = _summarize_variant_split(
                spec=base_spec,
                answerable_records=[
                    *confirmation_easy_baseline["answerable_records"],
                    *base_dev["answerable_records"],
                ],
                unanswerable_records=base_dev["unanswerable_records"],
                status="completed",
            )

    confirmation_easy: dict[str, Any] | None = None
    winner_combined_all: dict[str, Any] | None = None
    winner_spec = spec_map.get(winner_id)
    if winner_spec is not None and dev_reports[winner_id].get("status") == "completed":
        confirmation_easy = await _run_variant_on_items(
            spec=winner_spec,
            answerable_items=easy_items,
            unanswerable_items=[],
            chunks_by_qid=chunks_by_qid,
            retrieval_ms_by_qid=retrieval_ms_by_qid,
            embedder_key=embedder_key,
            embed_model=embed_label,
            judge_model=judge_model,
            ollama_url=ollama_url,
            ollama_available=ollama_available,
            available_models=available_models,
            cache_dir=cache_dir,
            use_cache=use_cache,
            per_question_timeout=per_question_timeout,
            run_f=run_f,
        )
        if confirmation_easy.get("status") == "completed":
            winner_dev = dev_reports[winner_id]
            winner_combined_all = _summarize_variant_split(
                spec=winner_spec,
                answerable_records=[
                    *confirmation_easy["answerable_records"],
                    *winner_dev["answerable_records"],
                ],
                unanswerable_records=winner_dev["unanswerable_records"],
                status="completed",
            )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report: dict[str, Any] = {
        "timestamp": timestamp,
        "ollama_url": ollama_url,
        "ollama_available": ollama_available,
        "embedder": embedder_key,
        "embed_model": embed_label,
        "judge_model": judge_model,
        "min_net_gain": min_net_gain,
        "preregistered_rule": preregistered_rule,
        "dev_variants": dev_reports,
        "paired_vs_baseline": paired_vs_baseline,
        "noise_estimate": noise_estimate,
        "selected_variant": winner_id,
        "selection_reason": selection_reason,
        "confirmation_easy_baseline": confirmation_easy_baseline,
        "confirmation_easy": confirmation_easy,
        "baseline_combined_all": baseline_combined_all,
        "winner_combined_all": winner_combined_all,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"ablation_{timestamp}.json"
    md_path = results_dir / f"ablation_{timestamp}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_ablation_markdown(report), encoding="utf-8")
    return report, json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled RAG ablation over variants A-I.")
    parser.add_argument("--ollama-url", default=OLLAMA_BASE_URL, help="Ollama base URL.")
    parser.add_argument("--base-model", default=OLLAMA_MODEL, help="Baseline answer model.")
    parser.add_argument("--judge-model", default=OLLAMA_MODEL, help="Secondary judge model.")
    parser.add_argument("--embed-model", default=DEFAULT_OLLAMA_EMBED_MODEL, help="Embed model.")
    parser.add_argument("--large-model", default=DEFAULT_LARGE_MODEL, help="Variant F model.")
    parser.add_argument(
        "--large-num-gpu",
        type=int,
        default=DEFAULT_LARGE_NUM_GPU,
        help="GPU layer count for Variant F partial offload.",
    )
    parser.add_argument(
        "--large-timeout",
        type=float,
        default=DEFAULT_LARGE_TIMEOUT,
        help="HTTP timeout (s) for Variant F.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANT_ORDER),
        help="Variant letters/IDs to run (comma- or space-separated, e.g. H,I,A,G,C).",
    )
    parser.add_argument(
        "--run-f",
        action="store_true",
        help="Actually execute Variant F instead of marking skipped_prior_timeout_non_result.",
    )
    parser.add_argument("--no-cache", action="store_true", help="Ignore existing cache files.")
    parser.add_argument("--skip-llm", action="store_true", help="Skip Ollama calls cleanly.")
    args = parser.parse_args()

    _, json_path, md_path = asyncio.run(
        run_ablation(
            ollama_url=args.ollama_url,
            base_model=args.base_model,
            judge_model=args.judge_model,
            embed_model=args.embed_model,
            large_model=args.large_model,
            large_num_gpu=args.large_num_gpu,
            large_timeout=args.large_timeout,
            variant_ids=parse_variant_ids(args.variants),
            run_f=args.run_f,
            use_cache=not args.no_cache,
            skip_llm=args.skip_llm,
        )
    )
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved JSON: {json_path}")
    print(f"Saved Markdown: {md_path}")


if __name__ == "__main__":
    main()
