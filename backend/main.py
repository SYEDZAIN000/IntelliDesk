"""
IntelliDesk -- Multi-Agent AI Research & Code Intelligence Platform

FastAPI entry point.

Run:
    uvicorn backend.main:app --reload --port 8000
"""

import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager, suppress
from uuid import uuid4

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.agents.router import build_and_cache_knn_index
from backend.config import (
    API_KEY,
    CORS_ORIGINS,
    DEFAULT_OLLAMA_EMBED_MODEL,
    EMBEDDING_BACKEND,
    HOST,
    LANGFUSE_ENABLED,
    LANGFUSE_HOST,
    LOOPBACK_HOSTS,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_ROUTER_MODEL,
    OLLAMA_WARMUP_ON_STARTUP,
    PORT,
    UPLOAD_DIR,
)
from backend.observability.logging import configure_logging, get_logger
from backend.observability.metrics import metrics_registry
from backend.rag.retriever import (
    EmbedderMismatchError,
    get_chroma_client,
    verify_collection_embedder,
)
from backend.routers import chat, health, metrics, stream, upload

# Fix Windows console encoding for non-ASCII output
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    with suppress(OSError, ValueError, AttributeError):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

configure_logging()
logger = get_logger("main")


async def _warmup_ollama_models() -> None:
    """Warm up answer, router, and embedding models in the background."""
    chat_models = [OLLAMA_MODEL]
    if OLLAMA_ROUTER_MODEL and OLLAMA_ROUTER_MODEL != OLLAMA_MODEL:
        chat_models.append(OLLAMA_ROUTER_MODEL)
    embed_model = (OLLAMA_EMBED_MODEL or DEFAULT_OLLAMA_EMBED_MODEL).strip()

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            for model_name in chat_models:
                await client.post(
                    f"{OLLAMA_BASE_URL}/api/chat",
                    json={"model": model_name, "messages": [], "keep_alive": OLLAMA_KEEP_ALIVE},
                )
            if EMBEDDING_BACKEND == "ollama" and embed_model:
                await client.post(
                    f"{OLLAMA_BASE_URL}/api/embed",
                    json={
                        "model": embed_model,
                        "input": ["warmup"],
                        "keep_alive": OLLAMA_KEEP_ALIVE,
                    },
                )
        try:
            index = await build_and_cache_knn_index(keep_alive=OLLAMA_KEEP_ALIVE)
            logger.info(
                "Router kNN index built and cached",
                extra={"event": "router_knn_cached", "num_examples": len(index.vectors)},
            )
        except Exception as exc:
            logger.warning(
                "Router kNN index build failed; hybrid router will fall back to rules + LLM",
                extra={
                    "event": "router_knn_unavailable",
                    "routing_method_fallback": "knn_unavailable",
                    "error": str(exc),
                },
            )
        logger.info(
            "Ollama models warmed up",
            extra={
                "event": "ollama_warmed",
                "chat_models": chat_models,
                "embed_model": embed_model if EMBEDDING_BACKEND == "ollama" else None,
                "keep_alive": OLLAMA_KEEP_ALIVE,
            },
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(
            "Ollama warmup skipped or failed",
            extra={"event": "ollama_warmup_warning", "error": str(exc)},
        )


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

    # Initialize ChromaDB and verify embedder consistency
    try:
        client = get_chroma_client()
        collections = client.list_collections()
        active_embedder = verify_collection_embedder(client=client)
        logger.info(
            "ChromaDB initialized",
            extra={
                "event": "chromadb_ready",
                "collection_count": len(collections),
                "embedder": active_embedder,
            },
        )
    except EmbedderMismatchError as exc:
        logger.error(
            "ChromaDB embedder mismatch at startup",
            extra={"event": "chromadb_embedder_mismatch", "error": str(exc)},
        )
        raise
    except Exception as exc:
        logger.warning(
            "ChromaDB initialization warning",
            extra={"event": "chromadb_warning", "error": str(exc)},
        )

    warmup_task: asyncio.Task[None] | None = None
    if OLLAMA_WARMUP_ON_STARTUP:
        warmup_task = asyncio.create_task(_warmup_ollama_models())

    logger.info(
        "IntelliDesk is ready",
        extra={
            "event": "ready",
            "api_url": f"http://{HOST}:{PORT}",
            "docs_url": f"http://{HOST}:{PORT}/docs",
        },
    )

    yield

    if warmup_task is not None and not warmup_task.done():
        warmup_task.cancel()
        with suppress(asyncio.CancelledError):
            await warmup_task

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
