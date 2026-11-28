"""Execution tracing for LangGraph nodes and agent LLM calls, with optional Langfuse."""

import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

from backend import config
from backend.observability.logging import get_logger
from backend.observability.metrics import metrics_registry

logger = get_logger("tracing")


def _preview(value: Any, max_len: int = 300) -> Any:
    if isinstance(value, str):
        return value if len(value) <= max_len else f"{value[:max_len]}..."
    if isinstance(value, dict):
        return {str(k): _preview(v, max_len=max_len) for k, v in list(value.items())[:10]}
    if isinstance(value, list):
        return [_preview(item, max_len=max_len) for item in value[:5]]
    return value


def _create_langfuse_client() -> Any | None:
    """Create a self-hosted Langfuse client when LANGFUSE_ENABLED is true."""
    if not config.LANGFUSE_ENABLED:
        return None
    if not config.LANGFUSE_PUBLIC_KEY or not config.LANGFUSE_SECRET_KEY:
        logger.warning(
            "Langfuse enabled without credentials; skipping Langfuse export.",
            extra={"event": "langfuse_skipped", "langfuse_host": config.LANGFUSE_HOST},
        )
        return None
    try:
        from langfuse import Langfuse
    except ImportError:
        logger.warning(
            "langfuse package is not installed; skipping Langfuse export.",
            extra={"event": "langfuse_missing"},
        )
        return None

    try:
        return Langfuse(
            public_key=config.LANGFUSE_PUBLIC_KEY,
            secret_key=config.LANGFUSE_SECRET_KEY,
            host=config.LANGFUSE_HOST,
        )
    except Exception as exc:
        logger.warning(
            "Failed to initialize Langfuse client.",
            extra={"event": "langfuse_init_error", "error": str(exc)},
        )
        return None


@dataclass
class NodeSpan:
    """Captured telemetry for a single LangGraph node or agent call."""

    node: str
    agent: str
    inputs: Any
    outputs: Any
    latency_ms: float
    token_counts: dict[str, int]
    status: str = "ok"
    error: str | None = None


@dataclass
class GraphTracer:
    """Per-request tracer capturing every LangGraph node and optional Langfuse trace."""

    query: str
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    routed_agent: str | None = None
    spans: list[NodeSpan] = field(default_factory=list)
    _langfuse_client: Any = field(default=None, init=False, repr=False)
    _langfuse_trace: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._langfuse_client = _create_langfuse_client()
        if self._langfuse_client is not None:
            with suppress(Exception):
                self._langfuse_trace = self._langfuse_client.trace(
                    id=self.trace_id,
                    name="intellidesk_langgraph",
                    input={"query": _preview(self.query)},
                )

    async def trace_node(
        self,
        node_name: str,
        inputs: dict[str, Any],
        fn: Callable[[], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Execute an async node/agent callable while recording span telemetry."""
        t0 = time.perf_counter()
        status = "ok"
        error_msg: str | None = None
        result: dict[str, Any] = {}
        try:
            result = await fn()
            return result
        except Exception as exc:
            status = "error"
            error_msg = str(exc)
            raise
        finally:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            routed_agent = str(result.get("route") or self.routed_agent or node_name)
            if node_name == "router" and result.get("route"):
                self.routed_agent = str(result["route"])

            tokens = {
                "prompt_tokens": int(result.get("prompt_tokens", 0)),
                "completion_tokens": int(result.get("completion_tokens", 0)),
                "total_tokens": int(result.get("total_tokens", 0)),
            }

            span = NodeSpan(
                node=node_name,
                agent=routed_agent,
                inputs=_preview(inputs),
                outputs=_preview(result) if status == "ok" else {"error": error_msg},
                latency_ms=latency_ms,
                token_counts=tokens,
                status=status,
                error=error_msg,
            )
            self.spans.append(span)

            metrics_registry.record_node_execution(
                node_name,
                latency_ms,
                agent=routed_agent if node_name != "router" else None,
                prompt_tokens=tokens["prompt_tokens"],
                completion_tokens=tokens["completion_tokens"],
                total_tokens=tokens["total_tokens"],
            )

            logger.info(
                "LangGraph node executed",
                extra={
                    "event": "langgraph_node_trace",
                    "trace_id": self.trace_id,
                    "node": node_name,
                    "routed_agent": routed_agent,
                    "inputs": span.inputs,
                    "outputs": span.outputs,
                    "latency_ms": latency_ms,
                    "token_counts": tokens,
                    "status": status,
                },
            )

            if self._langfuse_trace is not None:
                with suppress(Exception):
                    self._langfuse_trace.generation(
                        name=f"node:{node_name}",
                        input=span.inputs,
                        output=span.outputs,
                        usage={
                            "input": tokens["prompt_tokens"],
                            "output": tokens["completion_tokens"],
                            "total": tokens["total_tokens"],
                        },
                        metadata={
                            "node": node_name,
                            "routed_agent": routed_agent,
                            "latency_ms": latency_ms,
                            "status": status,
                        },
                    )

    def finish(self, output: str | None = None) -> dict[str, Any]:
        """Finalize and flush the trace summary (and Langfuse buffer if enabled)."""
        total_tokens = {
            "prompt_tokens": sum(s.token_counts["prompt_tokens"] for s in self.spans),
            "completion_tokens": sum(s.token_counts["completion_tokens"] for s in self.spans),
            "total_tokens": sum(s.token_counts["total_tokens"] for s in self.spans),
        }
        if self._langfuse_trace is not None:
            with suppress(Exception):
                self._langfuse_trace.update(
                    output={"response": _preview(output or ""), "routed_agent": self.routed_agent},
                    metadata={"token_counts": total_tokens},
                )
        if self._langfuse_client is not None:
            with suppress(Exception):
                self._langfuse_client.flush()

        return {
            "trace_id": self.trace_id,
            "routed_agent": self.routed_agent,
            "token_counts": total_tokens,
            "spans": [asdict(s) for s in self.spans],
        }
