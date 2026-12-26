"""
IntelliDesk Configuration

Centralized settings for Ollama, ChromaDB, file uploads, and model defaults.
All values can be overridden via environment variables.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ─── Paths ───────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
DB_PATH = BASE_DIR / "intellidesk.db"


# ─── LLM Providers & Model Tiering ───────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_ROUTER_MODEL = os.getenv("LLM_ROUTER_MODEL", "").strip()
LLM_AGENT_MODEL = os.getenv("LLM_AGENT_MODEL", "").strip()

# ─── Ollama ──────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_ROUTER_MODEL = os.getenv("OLLAMA_ROUTER_MODEL", "qwen3:1.7b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "")  # empty = uses DEFAULT_OLLAMA_EMBED_MODEL
DEFAULT_OLLAMA_EMBED_MODEL = os.getenv("DEFAULT_OLLAMA_EMBED_MODEL", "nomic-embed-text").strip()
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "ollama").strip().lower()
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "10m").strip()
OLLAMA_WARMUP_ON_STARTUP = os.getenv("OLLAMA_WARMUP_ON_STARTUP", "true").strip().lower() in {
    "1",
    "true",
    "yes",
}
ROUTER_STRATEGY = os.getenv("ROUTER_STRATEGY", "hybrid").strip().lower()
EVAL_JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", OLLAMA_MODEL).strip()
EVAL_ANSWER_MODEL = os.getenv("EVAL_ANSWER_MODEL", OLLAMA_MODEL).strip()
EVAL_ROUTER_MODEL = os.getenv("EVAL_ROUTER_MODEL", OLLAMA_ROUTER_MODEL).strip()

# ─── Anthropic ───────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
ANTHROPIC_ROUTER_MODEL = os.getenv("ANTHROPIC_ROUTER_MODEL", "claude-haiku-4-5")
ANTHROPIC_AGENT_MODEL = os.getenv("ANTHROPIC_AGENT_MODEL", "claude-sonnet-4-6")

# ─── OpenAI-Compatible ───────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_ROUTER_MODEL = os.getenv("OPENAI_ROUTER_MODEL", "gpt-4o-mini")
OPENAI_AGENT_MODEL = os.getenv("OPENAI_AGENT_MODEL", "gpt-4o")

# ─── Embeddings ──────────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ─── ChromaDB ────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = str(BASE_DIR / "chroma_data")

# ─── RAG Settings ────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "200"))
ANSWER_STRATEGY = os.getenv("ANSWER_STRATEGY", "baseline").strip().lower()
CASCADE_STAGE2_TIMEOUT = float(os.getenv("CASCADE_STAGE2_TIMEOUT", "60.0"))
ROUTER_UNLOAD_BETWEEN_STAGES = (
    os.getenv("ROUTER_UNLOAD_BETWEEN_STAGES", "false").strip().lower() in {"1", "true", "yes"}
)

# ─── Upload Limits ───────────────────────────────────────────────────
MAX_PDF_SIZE_MB = int(os.getenv("MAX_PDF_SIZE_MB", "20"))
MAX_CSV_SIZE_MB = int(os.getenv("MAX_CSV_SIZE_MB", "50"))
MAX_TEXT_SIZE_MB = int(os.getenv("MAX_TEXT_SIZE_MB", "5"))
MAX_UPLOAD_DIR_MB = int(os.getenv("MAX_UPLOAD_DIR_MB", "500"))
UPLOAD_CHUNK_SIZE = 64 * 1024
ALLOWED_EXTENSIONS = {
    ".pdf",
    ".csv",
    ".xlsx",
    ".xls",
    ".txt",
    ".py",
    ".js",
    ".java",
    ".cpp",
    ".c",
    ".go",
    ".rs",
}

# ─── Server & Security ───────────────────────────────────────────────
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
API_KEY = os.getenv("INTELLIDESK_API_KEY", "").strip()
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")
    if origin.strip() and origin.strip() != "*"
]

# ─── Observability (Self-Hosted Langfuse) ────────────────────────────
LANGFUSE_ENABLED = os.getenv("LANGFUSE_ENABLED", "false").lower() in {"1", "true", "yes"}
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "http://localhost:3000")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
