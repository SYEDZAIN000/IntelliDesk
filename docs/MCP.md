# IntelliDesk LLM Providers & MCP Server

## 1. Pluggable LLM Providers & Model Tiering

Select the active provider via `LLM_PROVIDER`:

- `ollama` (default): `OLLAMA_BASE_URL=http://127.0.0.1:11434`, router `OLLAMA_ROUTER_MODEL=qwen3:1.7b`, agents `OLLAMA_MODEL=qwen3:1.7b`
- `anthropic`: `ANTHROPIC_API_KEY`, router `ANTHROPIC_ROUTER_MODEL=claude-haiku-4-5`, agents `ANTHROPIC_AGENT_MODEL=claude-sonnet-4-6`
- `openai`: `OPENAI_API_KEY`, `OPENAI_BASE_URL=https://api.openai.com/v1` (or any OpenAI-compatible server), router `OPENAI_ROUTER_MODEL=gpt-4o-mini`, agents `OPENAI_AGENT_MODEL=gpt-4o`

Global tier overrides `LLM_ROUTER_MODEL` and `LLM_AGENT_MODEL` override the fast router and strong agent models for any provider.

### Router Strategy (`ROUTER_STRATEGY`)

`ROUTER_STRATEGY` defaults to `hybrid` (configurable to `baseline`, `few_shot`, `embedding_knn`, or `hybrid`):
- `hybrid`: deterministic rules first (file extensions, code fences, generic comparison wording) -> `nomic-embed-text` kNN (`k=7`, `top_sim>=0.55`, `margin>=0.20` calibrated via LOOCV on `eval/fixtures/router_train.json`) -> `few_shot` LLM fallback (`think=false`).

---

## 2. Running the MCP Server

IntelliDesk exposes its 4 specialized agents (`pdf_qa`, `code_review`, `data_analysis`, `debate`) as MCP tools over **stdio** and **Streamable HTTP**.

### Stdio Transport

```bash
python -m backend.mcp_server --transport stdio
```

### Streamable HTTP Transport

```bash
python -m backend.mcp_server --transport streamable-http --host 127.0.0.1 --port 8001
```

Endpoint: `http://127.0.0.1:8001/mcp`

---

## 3. Example MCP Client Config

### Stdio Client Config (`mcp_config.json`)

```json
{
  "mcpServers": {
    "intellidesk-stdio": {
      "command": "c:/Users/sz433/OneDrive/Desktop/ssssss0000/.venv/Scripts/python.exe",
      "args": ["-m", "backend.mcp_server", "--transport", "stdio"],
      "cwd": "c:/Users/sz433/OneDrive/Desktop/ssssss0000/intellidesk",
      "env": {
        "LLM_PROVIDER": "ollama",
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
        "OLLAMA_ROUTER_MODEL": "qwen3:1.7b",
        "OLLAMA_MODEL": "qwen3:1.7b",
        "ROUTER_STRATEGY": "hybrid"
      }
    }
  }
}
```

### Streamable HTTP Client Config (`mcp_config.json`)

```json
{
  "mcpServers": {
    "intellidesk-http": {
      "serverUrl": "http://127.0.0.1:8001/mcp"
    }
  }
}
```
