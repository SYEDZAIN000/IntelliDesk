"""Chat endpoint routed through the traced LangGraph multi-agent orchestrator."""

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from backend.auth import require_api_key
from backend.graph.orchestrator import run_agent_graph

router = APIRouter(prefix="/api", tags=["chat"])


class ConversationMessage(BaseModel):
    """Single conversation turn; client-supplied system roles are forbidden."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=20_000)
    conversation: list[ConversationMessage] = Field(default_factory=list, max_length=50)


class ChatResponse(BaseModel):
    response: str
    model: str
    agent: str | None = None
    trace_id: str | None = None


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
async def chat(request: ChatRequest) -> ChatResponse:
    """Route the user prompt through LangGraph and return the selected agent response."""
    history = [msg.model_dump() for msg in request.conversation]
    result = await run_agent_graph(request.message, history)
    return ChatResponse(
        response=result["response"],
        model=result["model"],
        agent=result["agent"],
        trace_id=result["trace_id"],
    )
