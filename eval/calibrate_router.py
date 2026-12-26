"""LOOCV router calibration & hybrid confusion matrix on eval/fixtures/router_train.json only."""

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.agents.router import (
    HYBRID_KNN_K,
    HYBRID_MARGIN_THRESHOLD,
    HYBRID_TOP_SIM_THRESHOLD,
    ROUTER_TRAIN_PATH,
    VALID_ROUTES,
    EmbeddingRouterIndex,
    classify_by_rules,
    classify_query_with_usage,
    embed_texts_ollama,
    load_router_train_examples,
)
from backend.config import DEFAULT_OLLAMA_EMBED_MODEL, OLLAMA_BASE_URL, OLLAMA_ROUTER_MODEL
from eval.metrics import wilson_interval
from eval.run import RESULTS_DIR

GRID_K: tuple[int, ...] = (3, 5, 7, 9)
GRID_TOP_SIM: tuple[float, ...] = (0.45, 0.50, 0.55, 0.60)
GRID_MARGIN: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25)
MIN_WILSON_LOWER = 0.80


def evaluate_loocv_grid(
    items: list[dict[str, str]],
    vectors: list[list[float]],
    *,
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL,
) -> list[dict[str, Any]]:
    """Evaluate all (k, top_sim, margin) grid points via LOOCV on router_train.json."""
    total = len(items)
    labels = [item["expected_route"] for item in items]
    rule_routes = [classify_by_rules(item["query"]) for item in items]
    rule_count = sum(1 for r in rule_routes if r is not None)

    rows: list[dict[str, Any]] = []
    for k in GRID_K:
        # Precompute kNN predictions for each non-rule query at this k
        non_rule_preds: list[tuple[dict[str, Any], str]] = []
        for idx in range(total):
            if rule_routes[idx] is not None:
                continue
            loo_index = EmbeddingRouterIndex(
                vectors=vectors[:idx] + vectors[idx + 1 :],
                labels=labels[:idx] + labels[idx + 1 :],
                embed_model=embed_model,
            )
            pred = loo_index.predict_from_vector(vectors[idx], k=k)
            non_rule_preds.append((pred, labels[idx]))

        for sim_t in GRID_TOP_SIM:
            for mar_t in GRID_MARGIN:
                accepted = 0
                correct_acc = 0
                for pred, expected in non_rule_preds:
                    if pred["top_sim"] >= sim_t and pred["margin"] >= mar_t:
                        accepted += 1
                        if pred["route"] == expected:
                            correct_acc += 1
                acc = (correct_acc / accepted) if accepted else 0.0
                wilson_lo, wilson_hi = (
                    wilson_interval(correct_acc, accepted) if accepted else (0.0, 0.0)
                )
                llm_count = total - rule_count - accepted
                rows.append(
                    {
                        "k": k,
                        "top_sim": sim_t,
                        "margin": mar_t,
                        "accepted": accepted,
                        "correct_accepted": correct_acc,
                        "accuracy_on_accepted": round(acc, 4),
                        "wilson_lower": round(wilson_lo, 4),
                        "wilson_upper": round(wilson_hi, 4),
                        "rule_count": rule_count,
                        "knn_count": accepted,
                        "llm_count": llm_count,
                        "rule_share": round(rule_count / total, 4),
                        "knn_share": round(accepted / total, 4),
                        "llm_share": round(llm_count / total, 4),
                    }
                )
    return rows


def select_best_grid_point(
    rows: list[dict[str, Any]],
    *,
    min_wilson_lower: float = MIN_WILSON_LOWER,
) -> dict[str, Any] | None:
    """Maximize kNN-accepted queries subject to 95% Wilson lower bound >= min_wilson_lower."""
    eligible = [r for r in rows if r["accepted"] > 0 and r["wilson_lower"] >= min_wilson_lower]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda r: (
            r["accepted"],
            r["wilson_lower"],
            r["accuracy_on_accepted"],
            r["top_sim"],
            r["margin"],
            -r["k"],
        ),
    )


async def evaluate_hybrid_loocv_confusion(
    items: list[dict[str, str]],
    vectors: list[list[float]],
    *,
    ollama_url: str,
    router_model: str,
    embed_model: str,
    knn_k: int = HYBRID_KNN_K,
    top_sim_threshold: float = HYBRID_TOP_SIM_THRESHOLD,
    margin_threshold: float = HYBRID_MARGIN_THRESHOLD,
) -> dict[str, Any]:
    """Run full hybrid pipeline (rules + kNN + LLM fallback) via LOOCV on router_train.json."""
    total = len(items)
    labels = [item["expected_route"] for item in items]
    confusion: dict[str, dict[str, int]] = {
        exp: {pred: 0 for pred in VALID_ROUTES} for exp in VALID_ROUTES
    }
    decision_counts: dict[str, int] = {"rule": 0, "knn": 0, "llm": 0}
    correct = 0

    for idx, item in enumerate(items):
        exp = item["expected_route"]
        rule_route = classify_by_rules(item["query"])
        if rule_route is not None:
            pred = rule_route
            method = "rule"
        else:
            loo_index = EmbeddingRouterIndex(
                vectors=vectors[:idx] + vectors[idx + 1 :],
                labels=labels[:idx] + labels[idx + 1 :],
                embed_model=embed_model,
            )
            knn_pred = loo_index.predict_from_vector(vectors[idx], k=knn_k)
            if knn_pred["top_sim"] >= top_sim_threshold and knn_pred["margin"] >= margin_threshold:
                pred = knn_pred["route"]
                method = "knn"
            else:
                # LOO LLM fallback: exclude current item from few-shot pool
                loo_items = items[:idx] + items[idx + 1 :]
                res = await classify_query_with_usage(
                    item["query"],
                    base_url=ollama_url,
                    model=router_model,
                    strategy="few_shot",
                    train_items=loo_items,
                    keep_alive="10m",
                )
                pred = str(res["route"])
                method = "llm"

        confusion[exp][pred] += 1
        decision_counts[method] += 1
        if pred == exp:
            correct += 1

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "decision_counts": decision_counts,
        "confusion_matrix": confusion,
    }


def format_calibration_markdown(
    *,
    ts: str,
    total_queries: int,
    rows: list[dict[str, Any]],
    selected: dict[str, Any] | None,
    current_row: dict[str, Any] | None,
    hybrid_loocv: dict[str, Any],
) -> str:
    lines = [
        f"# IntelliDesk Router LOOCV Calibration (`router_train.json`, {ts})",
        "",
        f"- **Dataset:** `eval/fixtures/router_train.json` ({total_queries} queries)",
        f"- **Selection rule:** maximize `accepted` subject to 95% Wilson lower bound >= "
        f"`{MIN_WILSON_LOWER:.2f}`",
        "",
    ]
    if selected:
        lines.append(
            f"- **Selected by rule:** `K={selected['k']}`, `top_sim={selected['top_sim']}`, "
            f"`margin={selected['margin']}` -> accepted `{selected['accepted']}` "
            f"(acc `{selected['accuracy_on_accepted']:.4f}`, "
            f"Wilson 95% CI `[{selected['wilson_lower']:.4f}, {selected['wilson_upper']:.4f}]`), "
            f"shares rule/knn/llm = `{selected['rule_share']:.2f}` / "
            f"`{selected['knn_share']:.2f}` / `{selected['llm_share']:.2f}`"
        )
    if current_row:
        lines.append(
            f"- **Baseline thresholds:** `K={current_row['k']}`, "
            f"`top_sim={current_row['top_sim']}`, `margin={current_row['margin']}` -> "
            f"accepted `{current_row['accepted']}` "
            f"(acc `{current_row['accuracy_on_accepted']:.4f}`, "
            f"Wilson 95% CI `[{current_row['wilson_lower']:.4f}, "
            f"{current_row['wilson_upper']:.4f}]`), "
            f"shares rule/knn/llm = `{current_row['rule_share']:.2f}` / "
            f"`{current_row['knn_share']:.2f}` / `{current_row['llm_share']:.2f}`"
        )

    lines.extend(
        [
            "",
            "## Full LOOCV Grid",
            "",
            "| k | top_sim | margin | accepted | acc_on_accepted | wilson_lo | "
            "rule (share) | knn (share) | llm (share) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        lines.append(
            f"| {r['k']} | {r['top_sim']:.2f} | {r['margin']:.2f} | {r['accepted']} | "
            f"{r['accuracy_on_accepted']:.4f} | {r['wilson_lower']:.4f} | "
            f"{r['rule_count']} ({r['rule_share']:.2f}) | "
            f"{r['knn_count']} ({r['knn_share']:.2f}) | {r['llm_count']} ({r['llm_share']:.2f}) |"
        )

    lines.extend(
        [
            "",
            "## Hybrid Pipeline LOOCV Confusion Matrix (`router_train.json`)",
            "",
            f"- **Thresholds:** `K={HYBRID_KNN_K}`, `top_sim={HYBRID_TOP_SIM_THRESHOLD}`, "
            f"`margin={HYBRID_MARGIN_THRESHOLD}`",
            f"- **Accuracy:** `{hybrid_loocv['accuracy']:.4f}` "
            f"({hybrid_loocv['correct']}/{hybrid_loocv['total']})",
            f"- **Decisions:** `{hybrid_loocv['decision_counts']}`",
            "",
            "| Expected \\ Predicted | pdf_qa | code_review | data_analysis | debate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    cm = hybrid_loocv["confusion_matrix"]
    for exp in VALID_ROUTES:
        row_vals = " | ".join(str(cm[exp][pred]) for pred in VALID_ROUTES)
        lines.append(f"| `{exp}` | {row_vals} |")

    return "\n".join(lines) + "\n"


async def run_calibration(
    *,
    train_path: Path = ROUTER_TRAIN_PATH,
    results_dir: Path = RESULTS_DIR,
    ollama_url: str = OLLAMA_BASE_URL,
    router_model: str = OLLAMA_ROUTER_MODEL,
    embed_model: str = DEFAULT_OLLAMA_EMBED_MODEL,
) -> Path:
    items = load_router_train_examples(train_path)
    vectors = await embed_texts_ollama(
        [item["query"] for item in items],
        base_url=ollama_url,
        embed_model=embed_model,
        keep_alive="10m",
    )
    rows = evaluate_loocv_grid(items, vectors, embed_model=embed_model)
    selected = select_best_grid_point(rows)
    current_row = next(
        (
            r
            for r in rows
            if r["k"] == HYBRID_KNN_K
            and r["top_sim"] == HYBRID_TOP_SIM_THRESHOLD
            and r["margin"] == HYBRID_MARGIN_THRESHOLD
        ),
        None,
    )
    hybrid_loocv = await evaluate_hybrid_loocv_confusion(
        items,
        vectors,
        ollama_url=ollama_url,
        router_model=router_model,
        embed_model=embed_model,
    )

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    md = format_calibration_markdown(
        ts=ts,
        total_queries=len(items),
        rows=rows,
        selected=selected,
        current_row=current_row,
        hybrid_loocv=hybrid_loocv,
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"router_calibration_{ts}.md"
    out_path.write_text(md, encoding="utf-8")
    print(md, flush=True)
    print(f"Saved: {out_path}", flush=True)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LOOCV router calibration on router_train.json.")
    parser.add_argument("--ollama-url", default=OLLAMA_BASE_URL)
    parser.add_argument("--router-model", default=OLLAMA_ROUTER_MODEL)
    parser.add_argument("--embed-model", default=DEFAULT_OLLAMA_EMBED_MODEL)
    args = parser.parse_args(argv)
    asyncio.run(
        run_calibration(
            ollama_url=args.ollama_url,
            router_model=args.router_model,
            embed_model=args.embed_model,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
