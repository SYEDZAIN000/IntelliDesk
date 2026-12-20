"""Chat endpoint routed through the traced LangGraph multi-agent orchestrator."""

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.auth import require_api_key
from backend.graph.orchestrator import run_agent_graph
from backend.rag.retriever import EmbedderMismatchError
from backend.routers.upload import get_owner_id

router = APIRouter(prefix="/api", tags=["chat"])


class ConversationMessage(BaseModel):
    """Single conversation turn; client-supplied system roles are forbidden."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


class SourceReference(BaseModel):
    """Citation metadata for a retrieved chunk passed to the answer model."""

    doc_id: str
    filename: str
    page: int | None = None
    score: float | None = None
    distance: float | None = None
    distance_metric: str | None = None
    snippet: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=20_000)
    conversation: list[ConversationMessage] = Field(default_factory=list, max_length=50)
    doc_ids: list[str] | None = None
    agent: Literal["auto", "pdf_qa", "code_review", "data_analysis", "debate"] = "auto"


class ChatResponse(BaseModel):
    response: str
    model: str
    agent: str | None = None
    route: str | None = None
    routing_method: str | None = None
    confidence: float | None = None
    routing_method_fallback: str | None = None
    trace_id: str | None = None
    sources: list[SourceReference] = Field(default_factory=list)
    answer_stage: str | None = None
    escalated: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
async def chat(
    request: ChatRequest,
    owner_id: str = Depends(get_owner_id),
) -> ChatResponse:
    """Route the user prompt through LangGraph and return the selected agent response."""
    history = [msg.model_dump() for msg in request.conversation]
    try:
        result = await run_agent_graph(
            request.message,
            history,
            owner_id=owner_id,
            doc_ids=request.doc_ids,
            agent=request.agent,
        )
    except EmbedderMismatchError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ChatResponse(
        response=result["response"],
        model=result["model"],
        agent=result["agent"],
        route=result.get("route"),
        routing_method=result.get("routing_method"),
        confidence=result.get("confidence"),
        routing_method_fallback=result.get("routing_method_fallback"),
        trace_id=result["trace_id"],
        sources=[SourceReference(**src) for src in result.get("sources", [])],
        answer_stage=result.get("answer_stage"),
        escalated=bool(result.get("escalated", False)),
        metadata=dict(result.get("metadata") or {}),
    )
