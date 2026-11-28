"""Health and service metadata endpoints."""

from fastapi import APIRouter

from backend.config import OLLAMA_MODEL

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Return a lightweight liveness response without leaking internal URLs."""
    return {
        "status": "ok",
        "service": "intellidesk",
        "ollama_model": OLLAMA_MODEL,
    }
