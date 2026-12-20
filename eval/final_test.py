"""Held-out final evaluation runner (`python -m eval.final_test`)."""

import argparse
import asyncio
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.config import DEFAULT_OLLAMA_EMBED_MODEL, OLLAMA_BASE_URL, OLLAMA_MODEL
from backend.rag.cascade import FEW_SHOT_MESSAGES, REF_SYSTEM_PROMPT, detect_refusal
from backend.rag.retriever import (
    format_untrusted_context,
    get_embedding_function,
    get_ephemeral_chroma_client,
    ingest_pdf,
    retrieve,
)
from eval.metrics import (
    _ANSWER_SYSTEM_PROMPT,
    compute_curated_fact_match,
    generate_grounded_answer,
    judge_reference_based,
)
from eval.run import RESULTS_DIR

FINAL_TEST_DIR = Path(__file__).resolve().parent / "fixtures" / "final_test"
FINAL_TEST_PDF_DIR = FINAL_TEST_DIR / "pdfs"
FINAL_TEST_QUESTIONS_PATH = FINAL_TEST_DIR / "qa_final.json"
FINAL_TEST_LOG_PATH = RESULTS_DIR / "final_test_runs.jsonl"


def _git_commit_sha() -> str:
    git_exe = shutil.which("git")
    if not git_exe:
        return "unknown"
    try:
        res = subprocess.run(  # noqa: S603
            [git_exe, "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        return res.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def compute_final_test_manifest(root: Path = FINAL_TEST_DIR) -> tuple[dict[str, str], str]:
    """Compute per-file SHA-256 hashes and overall manifest SHA-256 over final_test."""
    files: dict[str, str] = {}
    if root.exists():
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = path.relative_to(root).as_posix()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            files[rel] = digest
    manifest_hash = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    return files, manifest_hash


def validate_final_test_inputs(
    *,
    final_dir: Path = FINAL_TEST_DIR,
    pdf_dir: Path = FINAL_TEST_PDF_DIR,
    questions_path: Path = FINAL_TEST_QUESTIONS_PATH,
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Validate that held-out final_test directory, PDFs, and questions exist."""
    if not final_dir.exists():
        raise FileNotFoundError(f"final_test directory not found: {final_dir}")
    if not pdf_dir.exists():
        raise FileNotFoundError(f"final_test PDFs directory not found: {pdf_dir}")
    pdfs = sorted(p for p in pdf_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")
    if not questions_path.exists():
        raise FileNotFoundError(f"final_test questions file not found: {questions_path}")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"Questions file must be a non-empty JSON list: {questions_path}")
    return pdfs, questions


def _count_started_runs(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    count = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and rec.get("event") == "started":
            count += 1
    return count


def _append_run_log(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


async def run_final_test(
    *,
    final_dir: Path = FINAL_TEST_DIR,
    pdf_dir: Path = FINAL_TEST_PDF_DIR,
    questions_path: Path = FINAL_TEST_QUESTIONS_PATH,
    log_path: Path = FINAL_TEST_LOG_PATH,
    results_dir: Path = RESULTS_DIR,
    strategy: str = "cascade",
    answer_model: str = OLLAMA_MODEL,
    judge_model: str = OLLAMA_MODEL,
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    ollama_url: str = OLLAMA_BASE_URL,
    embedding_function: Any = None,
    stage2_timeout: float = 60.0,
) -> dict[str, Any]:
    """Run held-out final_test evaluation in an isolated temporary Chroma collection."""
    pdfs, questions = validate_final_test_inputs(
        final_dir=final_dir,
        pdf_dir=pdf_dir,
        questions_path=questions_path,
    )
    manifest_files, manifest_hash = compute_final_test_manifest(final_dir)

    embed_fn = embedding_function or get_embedding_function(
        "ollama",
        ollama_url=ollama_url,
        embed_model=embed_model,
    )
    chroma_client = get_ephemeral_chroma_client()
    collection_name = f"final_test_{uuid4().hex[:8]}"
    owner_id = "final_test"

    total_chunks = 0
    for pdf in pdfs:
        total_chunks += ingest_pdf(
            pdf,
            doc_id=pdf.name,
            filename=pdf.name,
            owner_id=owner_id,
            collection_name=collection_name,
            client=chroma_client,
            embedding_function=embed_fn,
        )

    # Verify retrieval succeeds before logging run start
    probe_chunks = retrieve(
        str(questions[0].get("question", "summary")),
        top_k=5,
        owner_id=owner_id,
        collection_name=collection_name,
        client=chroma_client,
        embedding_function=embed_fn,
    )
    if not probe_chunks:
        raise RuntimeError("Retrieval check returned 0 chunks for final_test corpus.")

    run_number = _count_started_runs(log_path) + 1
    print(f"run #{run_number}", flush=True)

    run_config = {
        "strategy": strategy,
        "answer_model": answer_model,
        "judge_model": judge_model,
        "embed_model": embed_model,
        "stage2_timeout": stage2_timeout,
        "num_pdfs": len(pdfs),
        "total_chunks": total_chunks,
    }
    _append_run_log(
        log_path,
        {
            "event": "started",
            "run_number": run_number,
            "timestamp": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit_sha(),
            "num_questions": len(questions),
            "manifest_hash": manifest_hash,
            "manifest_files": manifest_files,
            "config": run_config,
        },
    )

    records: list[dict[str, Any]] = []
    correct_count = 0
    escalated_count = 0
    for item in questions:
        q_text = str(item.get("question", ""))
        expected = str(item.get("expected_answer", ""))
        chunks = retrieve(
            q_text,
            top_k=5,
            owner_id=owner_id,
            collection_name=collection_name,
            client=chroma_client,
            embedding_function=embed_fn,
        )
        escalated = False
        stage = "baseline"
        if strategy == "cascade":
            ctx = format_untrusted_context(chunks, include_untrusted_preamble=False)
            stage1 = await generate_grounded_answer(
                q_text,
                ctx,
                ollama_url=ollama_url,
                model=answer_model,
                system_prompt=REF_SYSTEM_PROMPT,
                few_shot_messages=FEW_SHOT_MESSAGES,
                think=False,
            )
            answer_text = stage1["answer"]
            stage = "stage1"
            if detect_refusal(answer_text)["is_refusal"]:
                try:
                    stage2 = await generate_grounded_answer(
                        q_text,
                        ctx,
                        ollama_url=ollama_url,
                        model=answer_model,
                        system_prompt=REF_SYSTEM_PROMPT,
                        few_shot_messages=FEW_SHOT_MESSAGES,
                        think=True,
                        timeout=stage2_timeout,
                    )
                    answer_text = stage2["answer"]
                    stage = "stage2"
                    escalated = True
                    escalated_count += 1
                except Exception as exc:
                    print(f"Stage 2 fallback to Stage 1: {exc}", file=sys.stderr)
        else:
            ctx = format_untrusted_context(chunks, include_untrusted_preamble=True)
            res = await generate_grounded_answer(
                q_text,
                ctx,
                ollama_url=ollama_url,
                model=answer_model,
                system_prompt=_ANSWER_SYSTEM_PROMPT,
                think=False,
            )
            answer_text = res["answer"]

        verdict = await judge_reference_based(
            q_text,
            expected,
            answer_text,
            ollama_url=ollama_url,
            model=judge_model,
        )
        if verdict.get("verdict") == "correct":
            correct_count += 1
        fact_match = compute_curated_fact_match(answer_text, item.get("required_facts") or [])
        records.append(
            {
                "id": item.get("id"),
                "question": q_text,
                "answer": answer_text,
                "verdict": verdict.get("verdict"),
                "answer_stage": stage,
                "escalated": escalated,
                "fact_recall": fact_match.get("recall"),
            }
        )

    accuracy = round(correct_count / len(questions), 4)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    results_dir.mkdir(parents=True, exist_ok=True)
    report_json = results_dir / f"final_test_{ts}.json"
    report_md = results_dir / f"final_test_{ts}.md"

    report_payload = {
        "run_number": run_number,
        "timestamp": ts,
        "git_commit": _git_commit_sha(),
        "manifest_hash": manifest_hash,
        "manifest_files": manifest_files,
        "config": run_config,
        "summary": {
            "num_questions": len(questions),
            "correct": correct_count,
            "accuracy": accuracy,
            "escalated": escalated_count,
        },
        "records": records,
    }
    report_json.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
    md_lines = [
        f"# IntelliDesk final_test Report (run #{run_number}, {ts})",
        "",
        f"- **Manifest SHA-256:** `{manifest_hash}`",
        f"- **Strategy:** `{strategy}` | **Accuracy:** `{accuracy:.4f}` "
        f"({correct_count}/{len(questions)}) | **Escalated:** `{escalated_count}`",
        "",
        "## Manifest Files",
        "",
        *[f"- `{name}`: `{digest}`" for name, digest in manifest_files.items()],
    ]
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    _append_run_log(
        log_path,
        {
            "event": "completed",
            "run_number": run_number,
            "timestamp": datetime.now(UTC).isoformat(),
            "manifest_hash": manifest_hash,
            "report_json": str(report_json),
            "report_md": str(report_md),
            "summary": report_payload["summary"],
        },
    )
    return report_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run held-out final_test evaluation.")
    parser.add_argument("--strategy", default="cascade", choices=["baseline", "cascade"])
    parser.add_argument("--answer-model", default=OLLAMA_MODEL)
    parser.add_argument("--judge-model", default=OLLAMA_MODEL)
    parser.add_argument("--embed-model", default=DEFAULT_OLLAMA_EMBED_MODEL)
    parser.add_argument("--ollama-url", default=OLLAMA_BASE_URL)
    args = parser.parse_args(argv)
    try:
        asyncio.run(
            run_final_test(
                strategy=args.strategy,
                answer_model=args.answer_model,
                judge_model=args.judge_model,
                embed_model=args.embed_model,
                ollama_url=args.ollama_url,
            )
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
