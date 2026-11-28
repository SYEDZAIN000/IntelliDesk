# IntelliDesk Repository Audit

**Audit Date:** 2026-11-25  
**Target Directory:** `intellidesk/` (`c:\Users\sz433\OneDrive\Desktop\ssssss0000\intellidesk`)  
**Workspace Context:** The parent workspace (`ssssss0000/`) contains `.venv/` (only `pip 26.3` installed), an unrelated sibling repository `500-AI-Agents-Projects/`, and `intellidesk/`. Neither `ssssss0000/` nor `intellidesk/` is a Git repository.

> **Executive Summary:** `intellidesk` is currently a **minimal FastAPI scaffold** (12 Python files, 2 requirements files, 1 test file). Despite docstrings and configuration claiming **LangGraph orchestration, 4 specialized AI agents (PDF QA, Code Review, Data Analysis, Debate), ChromaDB RAG, SQLite persistence, and a React frontend**, **none of those components exist in the codebase**. Chat requests proxy directly to Ollama `/api/chat` with no retrieval, routing, or authentication, and file uploads only save raw bytes to disk without parsing or indexing.

---

## 1. Architecture Map & Request Flow

### 1.1 Module Inventory

Every tracked file currently present under `intellidesk/`:

| Path | Role | Key Symbols / Behaviour |
|---|---|---|
| `requirements.txt` | Core Python dependencies | Lists `fastapi>=0.110`, `httpx>=0.27`, `python-dotenv>=1.0`, `python-multipart>=0.0.9`, `uvicorn[standard]>=0.29`. `# chromadb>=0.5` is commented out. No `langgraph`, `langchain*`, PDF/CSV parsers, or embedding libraries are listed. |
| `requirements-dev.txt` | Dev/test dependencies | Includes `-r requirements.txt` and `pytest>=8.0`. |
| `backend/__init__.py` | Package marker | Docstring only. |
| `backend/config.py` | Central configuration | Calls `dotenv.load_dotenv()`; resolves `BASE_DIR`; creates `UPLOAD_DIR` (`backend/uploads/`) on import (`mkdir(exist_ok=True)`); defines `DB_PATH`, `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_EMBED_MODEL`, `EMBEDDING_MODEL`, `CHROMA_PERSIST_DIR`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVAL_TOP_K`, `MAX_PDF_SIZE_MB`, `MAX_CSV_SIZE_MB`, `ALLOWED_EXTENSIONS`, `HOST`, `PORT`, `CORS_ORIGINS`. |
| `backend/main.py` | FastAPI app & lifespan | Reconfigures Windows `stdout`/`stderr` to UTF-8; defines `lifespan()` startup checks (skippable via `INTELLIDESK_SKIP_STARTUP_CHECKS=1|true|yes`) that probe Ollama `GET /api/tags` and `get_chroma_client()`; mounts `CORSMiddleware`; includes routers `chat`, `upload`, `health`, `stream`; defines `GET /`. |
| `backend/rag/__init__.py` | Package marker | Docstring only. |
| `backend/rag/retriever.py` | Optional ChromaDB factory | Defines `get_chroma_client()`, which lazily imports `chromadb` (raising `RuntimeError` if uninstalled) and returns `chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)`. Contains no ingestion, chunking, embedding, or query logic. |
| `backend/routers/__init__.py` | Package marker | Docstring only. |
| `backend/routers/health.py` | Service metadata endpoint | Defines `GET /api/health` returning static JSON (`status`, `service`, `ollama_url`, `ollama_model`) without probing Ollama or ChromaDB. |
| `backend/routers/chat.py` | Direct Ollama chat proxy | Defines `ChatRequest` (`message` 1–20,000 chars, `conversation: list[dict[str, str]]`), `ChatResponse` (`response`, `model`), and `POST /api/chat`. Appends user message to `conversation` and `POST`s to `{OLLAMA_BASE_URL}/api/chat` with `stream: False` and 120s timeout. |
| `backend/routers/stream.py` | Pseudo-streaming wrapper | Defines `POST /api/chat/stream` accepting `ChatRequest`; awaits `backend.routers.chat.chat(request)` and yields `result.response` in a single `text/plain; charset=utf-8` chunk. |
| `backend/routers/upload.py` | Local disk file upload/list | Defines `_max_bytes(extension)`, `POST /api/upload` (checks suffix against `ALLOWED_EXTENSIONS`, reads `limit + 1` bytes into memory, writes `{uuid4().hex}{extension}` to `UPLOAD_DIR`), and `GET /api/files` (lists filenames and byte sizes in `UPLOAD_DIR`). |
| `tests/__init__.py` | Package marker | Docstring only. |
| `tests/test_api.py` | API regression suite | 6 `TestClient` tests covering `/`, `/api/health`, `/api/upload`, `/api/files`, unsupported extension rejection (`415`), mocked `/api/chat` (`200`), and empty message validation (`422`). |

### 1.2 Request & Execution Flows

```mermaid
flowchart LR
    Client["HTTP Client (No Frontend on Disk)"] --> FastAPI["FastAPI App (backend/main.py)\nCORSMiddleware"]
    FastAPI --> Root["GET /\nStatic endpoint map"]
    FastAPI --> Health["GET /api/health\nStatic metadata (no live check)"]
    FastAPI --> Upload["POST /api/upload & GET /api/files\n(backend/routers/upload.py)"]
    Upload --> Disk["Local Disk\nbackend/uploads/<uuid>.<ext>"]
    FastAPI --> Stream["POST /api/chat/stream\n(backend/routers/stream.py)"]
    Stream -->|awaits full response, yields 1 chunk| Chat["POST /api/chat\n(backend/routers/chat.py)"]
    FastAPI --> Chat
    Chat -->|POST /api/chat (stream=false)| Ollama["Ollama Server\nhttp://localhost:11434"]

    Lifespan["App Lifespan Startup"] -.->|GET /api/tags| Ollama
    Lifespan -.->|list_collections() then discard| Chroma["ChromaDB (Optional)\nbackend/rag/retriever.py"]

    Missing["MISSING: LangGraph + 4 Agents + RAG Ingestion + SQLite"]
    style Missing fill:#3b1d1d,stroke:#ff6b6b,color:#fff
```

**Step-by-step runtime flow:**
1. **Startup (`backend/main.py`):** Importing `backend.config` loads `.env` and creates `backend/uploads/`. On ASGI startup, `lifespan()` either skips checks (`INTELLIDESK_SKIP_STARTUP_CHECKS`) or checks `{OLLAMA_BASE_URL}/api/tags` and `chromadb.PersistentClient(CHROMA_PERSIST_DIR).list_collections()`, then discards the Chroma client.
2. **Health & Discovery (`GET /`, `GET /api/health`):** Return hardcoded metadata and configured `OLLAMA_BASE_URL` / `OLLAMA_MODEL` without checking downstream health.
3. **Chat (`POST /api/chat`, `POST /api/chat/stream`):** Neither endpoint invokes LangGraph, agents, SQLite, or ChromaDB. `chat()` forwards `request.conversation` + `{"role": "user", "content": request.message}` straight to Ollama `/api/chat`. `chat_stream()` awaits `chat()` and returns the entire string as one `StreamingResponse` chunk.
4. **Uploads (`POST /api/upload`, `GET /api/files`):** Files are validated solely by lowercase extension, buffered in memory, and stored as `{uuid4().hex}{ext}` on disk. No text extraction, chunking, embedding, ChromaDB upsert, or SQLite metadata persistence occurs.

---

## 2. Broken Imports, Dead Code, and Missing Files

### 2.1 Import & Environment Issues
* **Working-directory-coupled imports (`backend.*`):** All modules (`backend/main.py`, `backend/rag/retriever.py`, `backend/routers/*.py`, `tests/test_api.py`) use absolute `from backend...` imports. Launching Python/Uvicorn/Pytest from the parent workspace `ssssss0000/` or executing `python backend/main.py` directly fails with `ModuleNotFoundError: No module named 'backend'` unless `intellidesk/` is on `PYTHONPATH` / CWD.
* **Disabled RAG dependency (`requirements.txt:7`):** `chromadb>=0.5` is commented out in `requirements.txt`, yet `backend/main.py:68` calls `get_chroma_client()` during startup, which raises `RuntimeError` when `chromadb` is absent (caught as a startup warning).
* **Empty `.venv` & missing test dependencies:** During this audit, `..\.venv\Scripts\python.exe` contained only `pip 26.3`, and system Python 3.12 lacked `pytest`, `fastapi`, `uvicorn`, `python-dotenv`, and `python-multipart`, preventing live test execution (`tests/test_api.py` contains 6 tests previously recorded in `.pytest_cache/v/cache/nodeids`).

### 2.2 Dead / Unused Code & Configuration
* **`backend/config.py:19` — `DB_PATH`:** Configured as `BASE_DIR / "intellidesk.db"`, never imported or referenced anywhere.
* **`backend/config.py:25, 28` — `OLLAMA_EMBED_MODEL`, `EMBEDDING_MODEL`:** Defined and never imported or used anywhere.
* **`backend/config.py:34-36` — `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVAL_TOP_K`:** Defined and never imported or used anywhere.
* **`backend/config.py:44` & `backend/main.py:30` — `HOST`:** Imported into `backend/main.py` (`from backend.config import CORS_ORIGINS, HOST, PORT, UPLOAD_DIR`) and never referenced in `main.py`.
* **`backend/config.py:45` & `backend/main.py:76-77` — `PORT`:** Only formatted into startup `print()` statements; no `__main__` entrypoint binds Uvicorn to `HOST`/`PORT`.
* **`backend/rag/retriever.py:6-14` — `get_chroma_client()`:** Invoked solely at startup (`backend/main.py:68-71`) to count collections and immediately thrown away; no document indexing or retrieval path uses it.
* **`backend/routers/stream.py:11-23` — `chat_stream()`:** Implements a fake stream that awaits the entire non-streaming `chat()` response before yielding one chunk.

### 2.3 Missing Files & Unimplemented Components
* **Missing LangGraph Orchestrator:** No graph definition, router state, or node wiring exists (despite `backend/main.py:6` docstring and project specification).
* **Missing 4 Specialized Agents:** No PDF QA, Code Review, Data Analysis, or Debate agent modules exist (despite `backend/main.py:5` docstring). *(Note: `500-AI-Agents-Projects/` in the parent directory contains standalone sample folders like `02-code-review-agent`, `03-pdf-qa-agent`, `08-data-analysis-agent`, and `20-multi-agent-debate`, but none are connected to `intellidesk`.)*
* **Missing RAG Pipeline:** No document loaders (`.pdf`, `.csv`, `.xlsx`, source code), chunker, embedding client, vector upsert, or similarity search functions exist under `backend/rag/`.
* **Missing Database / Metadata Layer:** No SQLite schema or helper exists to persist chat threads or map `stored_name` UUIDs back to original filenames.
* **Missing Frontend (`intellidesk/frontend/`):** `frontend/src/App.jsx`, `frontend/src/App.css`, and `frontend/src/index.css` do not exist on disk (even though `CORS_ORIGINS` targets `localhost:5173` and `localhost:3000` and editor tabs referenced them).
* **Missing Project & Hygiene Files:** No `.gitignore`, `.env.example`, `README.md`, or `pyproject.toml`/`pytest.ini`.
* **Missing Tests:** `tests/test_api.py` has no tests for `POST /api/chat/stream`, oversized file rejection (`413`), Ollama error paths (`502`/`503`), or `conversation` validation.

---

## 3. Security Issues

### 3.1 Upload Handling (`backend/routers/upload.py`, `backend/config.py`)
* **Extension-only validation (no magic-byte / MIME verification):** `upload.py:21-23` only inspects `Path(file.filename or "").suffix.lower()`. Arbitrary binaries, polyglots, or HTML/SVG/script payloads renamed to `.txt` or `.pdf` are accepted and stored.
* **Broken per-type size limit mapping:** `_max_bytes(extension)` (`upload.py:13-15`) applies `MAX_PDF_SIZE_MB` (20 MB) only to `.pdf` and defaults to `MAX_CSV_SIZE_MB` (50 MB) for every other allowed extension (`.txt`, `.py`, `.js`, `.java`, `.cpp`, `.c`, `.go`, `.rs`, `.xlsx`, `.xls`).
* **Memory buffering DoS:** `await file.read(_max_bytes(extension) + 1)` (`upload.py:25`) loads up to 50 MB + 1 byte entirely into RAM per request instead of streaming chunks to disk. Concurrent uploads can exhaust process memory.
* **Unbounded disk usage & unauthenticated listing:** No total quota on `UPLOAD_DIR`, no delete/cleanup mechanism, and `GET /api/files` (`upload.py:35-42`) lets any unauthenticated caller enumerate stored files. *(Positive note: writing to `UPLOAD_DIR / f"{uuid4().hex}{extension}"` prevents filename-based path traversal on disk.)*
* **Unvalidated complex parser formats:** `.pdf`, `.xlsx`, `.xls`, and `.csv` are permitted, creating future exposure to PDF parser exploits, `.xlsx` zip-bombs/XXE, and CSV formula injection once ingestion is implemented.

### 3.2 CORS (`backend/main.py:95-101`, `backend/config.py:46`)
* **Overly broad CORS configuration with credentials:** `CORSMiddleware` sets `allow_credentials=True` alongside `allow_methods=["*"]` and `allow_headers=["*"]`.
* **Fragile origin parsing:** `CORS_ORIGINS = os.getenv("CORS_ORIGINS", ...).split(",")` (`config.py:46`) does not strip whitespace (breaking origins if spaces follow commas) and performs no validation against `*` combined with `allow_credentials=True`.
* **No authentication or CSRF protection:** Any allowed origin (or non-browser client) can call `/api/chat`, `/api/upload`, and `/api/files` without credentials or CSRF tokens.

### 3.3 Default Host Binding (`backend/config.py:44`, `backend/main.py:30`)
* **Insecure `0.0.0.0` default:** `HOST = os.getenv("HOST", "0.0.0.0")` (`config.py:44`) defaults to binding all network interfaces rather than `127.0.0.1`. While `main.py` does not currently invoke `uvicorn.run(host=HOST)`, any script or launcher reading `config.HOST` will immediately expose an unauthenticated LLM proxy and file upload server to the LAN/public network.

### 3.4 Secrets & Information Disclosure
* **No hardcoded secrets found:** No API keys, tokens, or `.env` files exist in `intellidesk/`.
* **Missing `.gitignore`:** Without a `.gitignore`, creating `.env`, `intellidesk.db`, `chroma_data/`, or uploading sensitive documents to `backend/uploads/` risks committing secrets/PII if version control is initialized.
* **Internal topology & file disclosure:**
  * `GET /api/health` (`backend/routers/health.py:13-18`) publicly exposes `ollama_url` and `ollama_model`.
  * `GET /api/files` (`backend/routers/upload.py:35-42`) publicly lists uploaded artifacts.
  * `backend/main.py:39, 63, 73` prints absolute server directory paths (`UPLOAD_DIR`) and raw exception messages to stdout.

### 3.5 Prompt Injection via Uploaded Docs & Chat Input (`backend/routers/chat.py`, `backend/routers/upload.py`, `backend/rag/retriever.py`)
* **Direct `system`-role & context injection in `/api/chat`:** `ChatRequest.conversation` (`chat.py:16`) is typed only as `list[dict[str, str]]` and spliced directly into `messages` (`chat.py:27`). Any caller can supply `{"role": "system", "content": "..."}` to override system instructions, inject arbitrary message keys, or bypass `message`'s `max_length=20_000` via huge `conversation` arrays (context flooding / DoS).
* **Indirect prompt injection risk for uploaded documents:** Although uploaded files are not yet fed into Ollama prompts, `upload.py` accepts untrusted `.pdf`, `.csv`, `.xlsx`, `.txt`, and source code without sanitization or provenance tagging. Once RAG and the 4 agents are wired up:
  * Adversarial instructions hidden inside PDFs, spreadsheets, or code comments will be retrieved verbatim into the LLM context.
  * If the planned **Data Analysis** or **Code Review** agent executes model-generated Python/SQL or invokes tools, indirect prompt injection in an uploaded document escalates directly to **Remote Code Execution (RCE)** or **local file/data exfiltration**.

---

## 4. Prioritized Fix List

### P0 — Critical (Security, Injection Boundaries, & Runtime Exposure)
1. **Lock down `ChatRequest.conversation` schema** — Enforce an explicit Pydantic message model allowing only `role: Literal["user", "assistant"]`, bounded `content` length, and bounded history length to block `system`-role injection and context-stuffing DoS.
   * File: `intellidesk/backend/routers/chat.py`
2. **Default `HOST` to `127.0.0.1`** — Change `HOST` default from `"0.0.0.0"` to `"127.0.0.1"` so local deployments are not inadvertently exposed on all interfaces.
   * Files: `intellidesk/backend/config.py`, `intellidesk/backend/main.py`
3. **Add authentication & tighten CORS** — Protect `/api/chat`, `/api/chat/stream`, `/api/upload`, and `/api/files` with a local bearer/API-key check (or session auth); strip/validate `CORS_ORIGINS`, explicitly enumerate allowed methods/headers, and disable `allow_credentials` unless cookie auth is required.
   * Files: `intellidesk/backend/main.py`, `intellidesk/backend/config.py`, `intellidesk/backend/routers/chat.py`, `intellidesk/backend/routers/stream.py`, `intellidesk/backend/routers/upload.py`
4. **Harden file upload validation & memory usage** — Stream uploads in fixed chunks (e.g., 64 KB–1 MB) rather than buffering up to 50 MB in RAM; verify magic bytes/content (e.g., `%PDF-`, valid UTF-8 for text/code, zip/OLE checks for spreadsheets); apply appropriate per-extension size limits; enforce an aggregate `UPLOAD_DIR` disk quota.
   * Files: `intellidesk/backend/routers/upload.py`, `intellidesk/backend/config.py`
5. **Establish prompt-injection & execution sandboxing before enabling RAG/agents** — Wrap retrieved document chunks in explicit untrusted-context delimiters, instruct agents to ignore directives inside retrieved documents, and never execute LLM-generated code from the Data Analysis agent outside an isolated sandbox (no host filesystem/network access).
   * Files: `intellidesk/backend/rag/retriever.py`, future `intellidesk/backend/agents/` & `intellidesk/backend/graph/`

### P1 — High (Missing Core Architecture & Broken Contracts)
6. **Implement the RAG ingestion & retrieval pipeline** — Restore `chromadb` (and add PDF/spreadsheet/text loaders + embedding dependencies) in `requirements.txt`; implement document parsing, chunking (`CHUNK_SIZE`, `CHUNK_OVERLAP`), embedding (`EMBEDDING_MODEL` / `OLLAMA_EMBED_MODEL`), ChromaDB indexing on upload, and top-k retrieval (`RETRIEVAL_TOP_K`).
   * Files: `intellidesk/requirements.txt`, `intellidesk/backend/rag/retriever.py`, `intellidesk/backend/routers/upload.py`
7. **Implement LangGraph orchestrator & the 4 specialized agents** — Build the LangGraph router/state graph and the PDF QA, Code Review, Data Analysis, and Debate agents, and route `/api/chat` through the orchestrator instead of calling Ollama directly.
   * Files: `intellidesk/backend/routers/chat.py`, new `intellidesk/backend/graph/`, new `intellidesk/backend/agents/`
8. **Implement true token streaming on `/api/chat/stream`** — Stream tokens incrementally from Ollama (`"stream": True`) or LangGraph async events (`astream_events`) instead of awaiting a full non-streaming response and yielding one chunk.
   * File: `intellidesk/backend/routers/stream.py`
9. **Wire SQLite persistence (`DB_PATH`)** — Persist original filenames, upload metadata, and conversation history in `intellidesk.db` (or remove `DB_PATH` if persistence is not desired).
   * Files: `intellidesk/backend/config.py`, `intellidesk/backend/routers/upload.py`, `intellidesk/backend/routers/chat.py`
10. **Restore or scaffold the missing `frontend/` app** — Create `intellidesk/frontend/` (or remove frontend CORS expectations if IntelliDesk is API-only).
    * Directory: `intellidesk/frontend/` (currently missing)

### P2 — Medium (Code Hygiene, Config, Packaging, & Test Coverage)
11. **Clean up unused imports & dead configuration** — Remove unused `HOST` import in `backend/main.py` and either wire or remove `OLLAMA_EMBED_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVAL_TOP_K`, and `DB_PATH`.
    * Files: `intellidesk/backend/main.py`, `intellidesk/backend/config.py`
12. **Sanitize `/api/health` output & add readiness probe** — Remove `ollama_url` (or restrict detailed diagnostics) from unauthenticated `/api/health`, and optionally add a readiness check that reports actual Ollama/ChromaDB connectivity.
    * File: `intellidesk/backend/routers/health.py`
13. **Add repository packaging & hygiene files** — Add `.gitignore` (excluding `.env`, `*.db`, `chroma_data/`, `backend/uploads/`, `__pycache__/`, `.pytest_cache/`), `.env.example`, `README.md`, and `pyproject.toml` (with `[tool.pytest.ini_options] pythonpath = ["."]`) so imports resolve cleanly regardless of CWD.
    * Files: `intellidesk/.gitignore`, `intellidesk/.env.example`, `intellidesk/pyproject.toml`, `intellidesk/README.md`
14. **Install dependencies & expand test suite** — Install `requirements-dev.txt` into `.venv` and add tests for `/api/chat/stream`, `413` oversized uploads, Ollama `502`/`503`/empty-response handling, `conversation` role validation, and future RAG/LangGraph routing.
    * Files: `intellidesk/requirements-dev.txt`, `intellidesk/tests/test_api.py`
