"""
IntelliDesk -- Multi-Agent AI Research & Code Intelligence Platform

FastAPI entry point.

Run:
    uvicorn backend.main:app --reload --port 8000
"""

import os
import sys
import time
from contextlib import asynccontextmanager, suppress
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.config import (
    API_KEY,
    CORS_ORIGINS,
    HOST,
    LANGFUSE_ENABLED,
    LANGFUSE_HOST,
    LOOPBACK_HOSTS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    PORT,
    UPLOAD_DIR,
)
from backend.observability.logging import configure_logging, get_logger
from backend.observability.metrics import metrics_registry
from backend.rag.retriever import get_chroma_client
from backend.routers import chat, health, metrics, stream, upload

# Fix Windows console encoding for non-ASCII output
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    with suppress(OSError, ValueError, AttributeError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

configure_logging()
logger = get_logger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info(
        "IntelliDesk starting up",
        extra={
            "event": "startup",
            "upload_dir": str(UPLOAD_DIR),
            "langfuse_enabled": LANGFUSE_ENABLED,
            "langfuse_host": LANGFUSE_HOST if LANGFUSE_ENABLED else None,
        },
    )

    if HOST not in LOOPBACK_HOSTS and not API_KEY:
        logger.warning(
            "Binding to non-loopback host without INTELLIDESK_API_KEY; "
            "authenticated endpoints will reject requests.",
            extra={"event": "non_loopback_without_api_key", "host": HOST},
        )

    if os.getenv("INTELLIDESK_SKIP_STARTUP_CHECKS", "").lower() in {"1", "true", "yes"}:
        logger.info("External service checks skipped", extra={"event": "startup_checks_skipped"})
        yield
        logger.info("IntelliDesk shutting down", extra={"event": "shutdown"})
        return

    # Verify Ollama connection
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                if any(OLLAMA_MODEL in m for m in models):
                    logger.info(
                        "Ollama connected",
                        extra={"event": "ollama_ready", "model": OLLAMA_MODEL},
                    )
                else:
                    logger.warning(
                        "Ollama connected but configured model not found",
                        extra={
                            "event": "ollama_model_missing",
                            "model": OLLAMA_MODEL,
                            "available_models": models,
                        },
                    )
            else:
                logger.warning(
                    "Ollama responded with unexpected HTTP status",
                    extra={"event": "ollama_unexpected_status", "status_code": resp.status_code},
                )
    except Exception as exc:
        logger.error(
            "Ollama not reachable",
            extra={"event": "ollama_unreachable", "ollama_url": OLLAMA_BASE_URL, "error": str(exc)},
        )

    # Initialize ChromaDB
    try:
        client = get_chroma_client()
        collections = client.list_collections()
        logger.info(
            "ChromaDB initialized",
            extra={"event": "chromadb_ready", "collection_count": len(collections)},
        )
    except Exception as exc:
        logger.warning(
            "ChromaDB initialization warning",
            extra={"event": "chromadb_warning", "error": str(exc)},
        )

    logger.info(
        "IntelliDesk is ready",
        extra={
            "event": "ready",
            "api_url": f"http://{HOST}:{PORT}",
            "docs_url": f"http://{HOST}:{PORT}/docs",
        },
    )

    yield

    logger.info("IntelliDesk shutting down", extra={"event": "shutdown"})


app = FastAPI(
    title="IntelliDesk",
    description="Multi-Agent AI Research & Code Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """Record per-request latency histograms, request counts, and structured access logs."""
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    t0 = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        route = request.scope.get("route")
        route_path = getattr(route, "path", None) or request.url.path
        metrics_registry.record_http_request(
            request.method,
            route_path,
            status_code,
            duration_ms,
        )
        logger.info(
            "HTTP request completed",
            extra={
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": route_path,
                "status_code": status_code,
                "latency_ms": duration_ms,
            },
        )


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key"],
)

app.include_router(chat.router)
app.include_router(upload.router)
app.include_router(health.router)
app.include_router(metrics.router)
app.include_router(stream.router)


@app.get("/")
async def root():
    return {
        "name": "IntelliDesk",
        "version": "1.0.0",
        "description": "Multi-Agent AI Research & Code Intelligence Platform",
        "endpoints": {
            "chat": "/api/chat",
            "chat_stream": "/api/chat/stream",
            "upload": "/api/upload",
            "files": "/api/files",
            "health": "/api/health",
            "metrics": "/api/metrics",
            "docs": "/docs",
        },
    }


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host=HOST, port=PORT)
