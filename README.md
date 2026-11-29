# IntelliDesk

FastAPI + LangGraph multi-agent RAG workspace (`pdf_qa`, `code_review`, `data_analysis`, `debate`) backed by ChromaDB and local Ollama (with optional Anthropic and OpenAI-compatible providers).

## Configuration

Copy `.env.example` to `.env` if overriding defaults:

- `OLLAMA_BASE_URL=http://127.0.0.1:11434`
- `OLLAMA_MODEL=qwen3:1.7b`, `OLLAMA_ROUTER_MODEL=qwen3:1.7b`
- `DEFAULT_OLLAMA_EMBED_MODEL=nomic-embed-text`
- `ROUTER_STRATEGY=hybrid` (`baseline`, `few_shot`, `embedding_knn`, `hybrid`)

See [docs/MCP.md](docs/MCP.md) for provider tiering and MCP server usage.

## Evaluation Suite

Run using the project virtualenv (`..\.venv\Scripts\python.exe`):

```bash
# Full evaluation (RAG hash vs nomic-embed-text, 4-router comparison, 20-sample faithfulness + fact check)
python -m eval.run

# Write detailed error analysis report to eval/results/error_analysis_<timestamp>.md
python -m eval.run --error-analysis

# Also rerun the sampled questions using Anthropic (requires ANTHROPIC_API_KEY)
python -m eval.run --error-analysis --answer-provider anthropic

# Offline retrieval-only evaluation (skips Ollama)
python -m eval.run --skip-llm
```

## Development

```bash
make test
make lint
```
