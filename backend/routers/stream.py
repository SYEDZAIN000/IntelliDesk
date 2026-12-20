"""SSE chat route returning the completed response and a final done event with sources."""

import json

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from backend.auth import require_api_key
from backend.routers.chat import ChatRequest, chat
from backend.routers.upload import get_owner_id

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat/stream", dependencies=[Depends(require_api_key)])
async def chat_stream(
    request: ChatRequest,
    owner_id: str = Depends(get_owner_id),
) -> StreamingResponse:
    """Return the chat response over SSE with a final done event containing sources."""
    result = await chat(request, owner_id=owner_id)

    async def body():
        yield f"event: message\ndata: {json.dumps({'content': result.response})}\n\n"
        yield f"event: done\ndata: {result.model_dump_json()}\n\n"

    return StreamingResponse(body(), media_type="text/event-stream; charset=utf-8")
