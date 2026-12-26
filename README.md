# IntelliDesk

FastAPI + LangGraph multi-agent RAG workspace (`pdf_qa`, `code_review`, `data_analysis`, `debate`) backed by ChromaDB and local Ollama (with optional Anthropic and OpenAI-compatible providers).

## Configuration

Copy `.env.example` to `.env` if overriding defaults:

- `OLLAMA_BASE_URL=http://127.0.0.1:11434`
- `OLLAMA_MODEL=qwen3:1.7b`, `OLLAMA_ROUTER_MODEL=qwen3:1.7b`
- `EMBEDDING_BACKEND=ollama`, `DEFAULT_OLLAMA_EMBED_MODEL=nomic-embed-text` (`hash` only as explicit fallback)
- `OLLAMA_KEEP_ALIVE=10m`, `OLLAMA_WARMUP_ON_STARTUP=true`, `MAX_PDF_PAGES=200`
- `ANSWER_STRATEGY=baseline` (`baseline` or `cascade`; `CASCADE_STAGE2_TIMEOUT=60.0`)
- `ROUTER_STRATEGY=hybrid` (`baseline`, `few_shot`, `embedding_knn`, `hybrid`)

## Documents, Scoping, and Citations

- `POST /api/upload` validates files, ingests PDFs into ChromaDB in a background threadpool, and returns `doc_id`, `pages`, and `chunks_ingested` (image-only/empty PDFs return `422`; exceeding `MAX_PDF_PAGES` returns `413`).
- `GET /api/documents` lists all uploaded files (PDF and non-PDF with `type` and `pages`/`chunks`), and `DELETE /api/documents/{doc_id}` removes both Chroma chunks and the stored file.
- Pass `X-Session-Id` (defaults to `"default"`) to isolate documents per session/owner, and optional `doc_ids` on `POST /api/chat` to scope retrieval.
- `ChatResponse.sources` (and `/api/chat/stream`'s final SSE `done` event) return `doc_id`, `filename`, `page`, `score`, `distance`, `distance_metric`, and `snippet`:
  - For `cosine` collections (default): `score = clamp(1.0 - distance, 0.0, 1.0)`.
  - For `l2` / `ip` collections: `score = 1.0 / (1.0 + max(0.0, distance))`.
- Run a live end-to-end check against a running server with `python scripts/smoke.py`.

## Router

- **Three-stage `hybrid` design:**
  1. **Deterministic rules** (`code` fences/extensions -> `code_review`, tabular extensions -> `data_analysis`, `.pdf` -> `pdf_qa`, explicit `pros and cons`/`trade-offs`/`compare ... vs ...` -> `debate`).
  2. **Embedding kNN** (`nomic-embed-text` cosine-weighted top-k over `eval/fixtures/router_train.json`, cached at startup).
  3. **Few-shot LLM fallback** (`qwen3:1.7b`, balanced 2 examples/class) with a document-aware preference: when `has_documents=True` and no strong rule fires, `pdf_qa` is preferred over `debate` unless explicit debate wording is present.
- **Threshold calibration:** Chosen via LOOCV on `eval/fixtures/router_train.json` only (100 queries), maximizing kNN-accepted queries subject to a 95% Wilson lower bound >= `0.80` (`K=5`, `top_sim=0.45`, `margin=0.15`; 50 accepted at `0.9200` accuracy, Wilson CI `[0.8116, 0.9685]`).
- **Held-out results (`eval/fixtures/router_queries.json`, 40 queries):** `baseline` `0.5500 [0.398, 0.693]` (22/40), `few_shot` `0.9750 [0.871, 0.996]` (39/40), `embedding_knn` `1.0000 [0.912, 1.000]` (40/40), `hybrid` `1.0000 [0.912, 1.000]` (40/40). *(Note: this held-out set was evaluated several times across runs without tuning on it.)*
- **Server-path latency:** With `ROUTER_UNLOAD_BETWEEN_STAGES=false` and `OLLAMA_KEEP_ALIVE=10m`, both `nomic-embed-text` (336 MB) and `qwen3:1.7b` (1.7 GB) stay loaded at 100% GPU (~2.04 GB total VRAM); 30 consecutive server-path routing calls measured `p50 = 1249.06 ms`, `p95 = 2164.21 ms`.
- **Known limits:** The 40-query held-out set contains clean, well-formed queries; evaluation on noisy/ambiguous real-world queries (`eval/fixtures/router_realistic/`, via `python -m eval.router_realistic`) is pending.

See [docs/MCP.md](docs/MCP.md) for provider tiering and MCP server usage.

## Evaluation Suite

Run using the project virtualenv (`..\.venv\Scripts\python.exe`):

```bash
# Full evaluation (RAG hash vs nomic-embed-text, 4-router comparison, 20-sample faithfulness + fact check)
python -m eval.run

# Write detailed error analysis report to eval/results/error_analysis_<timestamp>.md
python -m eval.run --error-analysis

# Generate blank human labeling template from error_analysis_<timestamp>.md
python -m eval.generate_human_labels_template

# Also rerun the sampled questions using Anthropic (requires ANTHROPIC_API_KEY)
python -m eval.run --error-analysis --answer-provider anthropic

# Offline retrieval-only evaluation (skips Ollama)
python -m eval.run --skip-llm

# Held-out final_test evaluation (reads gitignored eval/fixtures/final_test/qa_final.json + pdfs/)
# Ingests into an isolated temporary Chroma collection (owner_id="final_test", nomic-embed-text)
python -m eval.final_test
```

### Evaluation Metric Revision Notes

The RAG generation and fact-checking metrics were revised after inspecting
[eval/results/error_analysis_20261129T095246Z.md](eval/results/error_analysis_20261129T095246Z.md):

- **Reference-Based Judge & Refusal Separation:** Replaced the context-only faithfulness score
  (which previously rewarded wrongful refusals with `1.0`) with a reference-based judge classifying
  each answer as `correct`, `incorrect`, or `refusal`. Headline generation accuracy is
  `correct / all sampled` (counting refusals and incorrect answers as failures), alongside
  non-refusal accuracy (`N`), `refusal_rate`, and verdict counts (`C/I/R`).
- **Context-Contains-Facts Diagnostic:** Checks whether the exact formatted (and truncated, if
  configured) context string sent to the answer model contains `required_facts`, reporting
  `answer_in_context_rate`, `refusal_when_answer_in_context_rate`, and splitting failures into
  `(i) answer not in context` vs `(ii) answer in context, generation failed`.
- **Curated `required_facts` & `legacy_fact_recall`:** Replaced auto-extracted keyword matching
  with 1–3 curated `required_facts` per answerable question written from `question` +
  `expected_answer`, while keeping the original auto-extracted score as `legacy_fact_recall` for
  before/after comparison. Two synonym aliases (`APAC` / `Asia-Pacific` and `HTML-escaped` /
  `HTML-escaping`) were added post-hoc after error analysis.
- **Separate Unanswerable Abstention & Human Agreement:** Added 10 in-domain `unanswerable`
  questions (`qa-71`..`qa-80`) scored separately for abstention accuracy, plus a human labeling
  template ([eval/fixtures/human_labels.json](eval/fixtures/human_labels.json)) with percent
  agreement and Cohen's kappa reporting.

## Development

```bash
make test
make lint
```
