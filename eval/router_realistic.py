"""Held-out realistic router evaluation runner (`python -m eval.router_realistic`)."""

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.agents.router import (
    DEFAULT_ROUTE,
    HYBRID_KNN_K,
    HYBRID_MARGIN_THRESHOLD,
    HYBRID_TOP_SIM_THRESHOLD,
    ROUTER_TRAIN_PATH,
    VALID_ROUTES,
    EmbeddingRouterIndex,
    classify_query_with_usage,
    embed_texts_ollama,
    load_router_train_examples,
)
from backend.config import DEFAULT_OLLAMA_EMBED_MODEL, OLLAMA_BASE_URL, OLLAMA_ROUTER_MODEL
from eval.metrics import wilson_interval
from eval.run import RESULTS_DIR

ROUTER_REALISTIC_DIR = Path(__file__).resolve().parent / "fixtures" / "router_realistic"
ROUTER_REALISTIC_LOG_PATH = RESULTS_DIR / "router_realistic_runs.jsonl"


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


def load_router_realistic_items(realistic_dir: Path = ROUTER_REALISTIC_DIR) -> list[dict[str, Any]]:
    """Load and validate held-out realistic router queries from *.json files."""
    if not realistic_dir.exists():
        raise FileNotFoundError(f"router_realistic directory not found: {realistic_dir}")
    json_files = sorted(p for p in realistic_dir.iterdir() if p.is_file() and p.suffix == ".json")
    if not json_files:
        raise FileNotFoundError(f"No .json files found in {realistic_dir}")

    items: list[dict[str, Any]] = []
    for path in json_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list in {path}")
        for entry in payload:
            if not isinstance(entry, dict):
                raise ValueError(f"Expected JSON object items in {path}")
            if entry.get("expected_route") not in VALID_ROUTES:
                raise ValueError(f"Invalid expected_route in {path}: {entry.get('expected_route')}")
            items.append(
                {
                    "id": str(entry.get("id") or f"{path.stem}_{len(items) + 1}"),
                    "query": str(entry["query"]),
                    "expected_route": str(entry["expected_route"]),
                    "has_documents": bool(entry.get("has_documents", False)),
                }
            )
    if not items:
        raise ValueError(f"No query items found in {realistic_dir}")
    return items


def _accuracy_with_ci(correct: int, total: int) -> dict[str, Any]:
    if total == 0:
        return {"correct": 0, "total": 0, "accuracy": 0.0, "wilson_95": [0.0, 0.0]}
    acc = round(correct / total, 4)
    lo, hi = wilson_interval(correct, total)
    return {
        "correct": correct,
        "total": total,
        "accuracy": acc,
        "wilson_95": [round(lo, 4), round(hi, 4)],
    }


def _count_runs(log_path: Path) -> int:
    if not log_path.exists():
        return 0
    return sum(1 for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip())


async def run_router_realistic(
    *,
    realistic_dir: Path = ROUTER_REALISTIC_DIR,
    log_path: Path = ROUTER_REALISTIC_LOG_PATH,
    results_dir: Path = RESULTS_DIR,
    train_path: Path = ROUTER_TRAIN_PATH,
    ollama_url: str = OLLAMA_BASE_URL,
    router_model: str = OLLAMA_ROUTER_MODEL,
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    knn_index: EmbeddingRouterIndex | None = None,
    compute_similarity: bool = True,
) -> dict[str, Any]:
    """Run the hybrid router once on eval/fixtures/router_realistic/*.json."""
    items = load_router_realistic_items(realistic_dir)
    train_items = load_router_train_examples(train_path)
    index = knn_index or await EmbeddingRouterIndex.build(
        base_url=ollama_url,
        embed_model=embed_model,
        train_items=train_items,
    )

    max_train_sim: float | None = None
    if compute_similarity and index.vectors:
        q_vecs = await embed_texts_ollama(
            [item["query"] for item in items],
            base_url=ollama_url,
            embed_model=index.embed_model,
        )
        max_sim = 0.0
        for qv in q_vecs:
            for tv in index.vectors:
                sim = sum(a * b for a, b in zip(qv, tv, strict=True))
                if sim > max_sim:
                    max_sim = sim
        max_train_sim = round(max_sim, 4)

    confusion: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in VALID_ROUTES} for exp in VALID_ROUTES
    }
    per_route_counts: dict[str, list[int]] = {r: [0, 0] for r in VALID_ROUTES}
    split_counts: dict[str, list[int]] = {
        "has_documents_true": [0, 0],
        "has_documents_false": [0, 0],
    }
    doc_misroutes_by_pred: dict[str, list[dict[str, Any]]] = defaultdict(list)
    doc_questions_total = 0
    doc_questions_no_access_misroutes = 0

    records: list[dict[str, Any]] = []
    total_correct = 0
    for item in items:
        res = await classify_query_with_usage(
            item["query"],
            base_url=ollama_url,
            model=router_model,
            strategy="hybrid",
            train_items=train_items,
            knn_index=index,
            embed_model=embed_model,
            knn_k=HYBRID_KNN_K,
            hybrid_top_sim=HYBRID_TOP_SIM_THRESHOLD,
            hybrid_margin=HYBRID_MARGIN_THRESHOLD,
            has_documents=item["has_documents"],
        )
        pred = str(res.get("route", DEFAULT_ROUTE))
        exp = item["expected_route"]
        is_correct = int(pred == exp)
        total_correct += is_correct
        confusion[exp][pred] = confusion[exp].get(pred, 0) + 1

        per_route_counts[exp][0] += is_correct
        per_route_counts[exp][1] += 1

        split_key = "has_documents_true" if item["has_documents"] else "has_documents_false"
        split_counts[split_key][0] += is_correct
        split_counts[split_key][1] += 1

        if item["has_documents"] and exp == "pdf_qa":
            doc_questions_total += 1
            if pred != "pdf_qa":
                doc_questions_no_access_misroutes += 1
                doc_misroutes_by_pred[pred].append(
                    {
                        "id": item["id"],
                        "query": item["query"],
                        "routing_method": res.get("routing_method"),
                    }
                )

        records.append(
            {
                "id": item["id"],
                "query": item["query"],
                "expected_route": exp,
                "predicted_route": pred,
                "has_documents": item["has_documents"],
                "routing_method": res.get("routing_method"),
                "confidence": res.get("confidence"),
                "correct": bool(is_correct),
            }
        )

    run_number = _count_runs(log_path) + 1
    print(f"router_realistic run #{run_number}", flush=True)
    if max_train_sim is not None:
        print(f"Max cosine similarity vs router_train.json: {max_train_sim}", flush=True)

    summary = {
        "overall": _accuracy_with_ci(total_correct, len(items)),
        "per_route": {r: _accuracy_with_ci(c, t) for r, (c, t) in per_route_counts.items()},
        "by_has_documents": {k: _accuracy_with_ci(c, t) for k, (c, t) in split_counts.items()},
        "no_doc_access_misroutes": {
            "count": doc_questions_no_access_misroutes,
            "total_doc_questions": doc_questions_total,
            "by_predicted_route": dict(doc_misroutes_by_pred),
        },
        "max_cosine_sim_vs_train": max_train_sim,
    }

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    results_dir.mkdir(parents=True, exist_ok=True)
    report_json = results_dir / f"router_realistic_{ts}.json"
    report_md = results_dir / f"router_realistic_{ts}.md"
    payload = {
        "run_number": run_number,
        "timestamp": ts,
        "git_commit": _git_commit_sha(),
        "summary": summary,
        "confusion_matrix": confusion,
        "records": records,
    }
    report_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# IntelliDesk router_realistic Report (run #{run_number}, {ts})",
        "",
        f"- **Overall Accuracy:** `{summary['overall']['accuracy']:.4f}` "
        f"({total_correct}/{len(items)}, 95% CI {summary['overall']['wilson_95']})",
        f"- **No-Document-Access Misroutes (`has_documents=true`, `expected=pdf_qa`, "
        f"`pred!=pdf_qa`):** `{doc_questions_no_access_misroutes}` / `{doc_questions_total}`",
        f"- **Max Cosine Similarity vs `router_train.json`:** `{max_train_sim}`",
        "",
        "## Misroutes on `has_documents=true` Document Questions (Grouped by Predicted Route)",
        "",
    ]
    if not doc_misroutes_by_pred:
        md_lines.append("- None")
    else:
        for pred_route, mis_items in sorted(doc_misroutes_by_pred.items()):
            md_lines.append(f"### Predicted `{pred_route}` ({len(mis_items)})")
            for m in mis_items:
                md_lines.append(f"- `{m['id']}` ({m['routing_method']}): {m['query']}")
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "run_number": run_number,
                    "timestamp": datetime.now(UTC).isoformat(),
                    "git_commit": _git_commit_sha(),
                    "summary": summary,
                    "report_json": str(report_json),
                    "report_md": str(report_md),
                }
            )
            + "\n"
        )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate hybrid router on realistic queries.")
    parser.add_argument("--ollama-url", default=OLLAMA_BASE_URL)
    parser.add_argument("--router-model", default=OLLAMA_ROUTER_MODEL)
    parser.add_argument("--embed-model", default=DEFAULT_OLLAMA_EMBED_MODEL)
    args = parser.parse_args(argv)
    try:
        asyncio.run(
            run_router_realistic(
                ollama_url=args.ollama_url,
                router_model=args.router_model,
                embed_model=args.embed_model,
            )
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
