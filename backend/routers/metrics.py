"""Metrics endpoint exposing request counts, latency histograms, and agent telemetry."""

from typing import Any

from fastapi import APIRouter, Depends

from backend.auth import require_api_key
from backend.observability.metrics import metrics_registry

router = APIRouter(prefix="/api", tags=["metrics"])


@router.get("/metrics", dependencies=[Depends(require_api_key)])
async def metrics() -> dict[str, Any]:
    """Return accumulated HTTP request counts, latency histograms, and agent metrics."""
    return metrics_registry.snapshot()
