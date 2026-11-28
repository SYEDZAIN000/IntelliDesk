"""Streaming-compatible chat route."""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from backend.auth import require_api_key
from backend.routers.chat import ChatRequest, chat

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat/stream", dependencies=[Depends(require_api_key)])
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Return the normal chat result as a one-chunk stream."""
    result = await chat(request)

    async def body():
        yield result.response

    return StreamingResponse(body(), media_type="text/plain; charset=utf-8")
