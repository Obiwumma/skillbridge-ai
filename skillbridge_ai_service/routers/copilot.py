"""
routers/copilot.py — SkillBridge AI Service

POST /v1/chat         — send a message, get a response
DELETE /v1/chat/{id}  — clear a session (user ends conversation)
GET /v1/chat/{id}     — get session info (turn count, current node)
"""

import time
import uuid
import logging
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from schemas.contracts import AIResponse
from services.copilot import chat, _session_store, cleanup_expired_sessions
from core.config import GEMINI_MODEL

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["AI Copilot"])


class CopilotRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    conversation_id: str                    # frontend generates this UUID per chat session
    message: str
    context: Optional[dict] = {}

    @property
    def current_node(self) -> str:
        return self.context.get("current_node", "") if self.context else ""

    @property
    def target_role(self) -> str:
        return self.context.get("target_role", "") if self.context else ""


@router.post("/chat", summary="Send a message to the AI learning copilot")
async def chat_endpoint(body: CopilotRequest):
    start_time = time.time()
    req_id = body.request_id

    if not body.message.strip():
        return JSONResponse(
            status_code=422,
            content=AIResponse.error(req_id, "EMPTY_MESSAGE", "Message cannot be empty"),
        )

    try:
        data = chat(
            conversation_id=body.conversation_id,
            user_id=body.user_id,
            message=body.message,
            current_node=body.current_node,
            target_role=body.target_role,
            request_id=req_id,
        )

        response = AIResponse.ok(
            request_id=req_id,
            data=data,
            model=GEMINI_MODEL,
            start_time=start_time,
        )
        return JSONResponse(content=response.model_dump())

    except RuntimeError as e:
        logger.error(f"[{req_id}] Copilot error: {e}")
        return JSONResponse(
            status_code=503,
            content=AIResponse.error(req_id, "COPILOT_ERROR", str(e)),
        )
    except Exception as e:
        logger.exception(f"[{req_id}] Unexpected copilot error")
        return JSONResponse(
            status_code=500,
            content=AIResponse.error(req_id, "INTERNAL_ERROR", "Copilot failed unexpectedly"),
        )


@router.delete(
    "/chat/{conversation_id}",
    summary="Clear a conversation session",
)
async def clear_session(conversation_id: str):
    """
    Clears the in-memory session for a conversation_id.
    Call this when the user closes the chat or navigates away from a node.
    """
    if conversation_id in _session_store:
        del _session_store[conversation_id]
        logger.info(f"Session {conversation_id} cleared")
        return JSONResponse(content={"success": True, "message": "Session cleared"})
    return JSONResponse(
        status_code=404,
        content={"success": False, "message": "Session not found"},
    )


@router.get(
    "/chat/{conversation_id}",
    summary="Get session info",
)
async def get_session_info(conversation_id: str):
    """Returns metadata about an active session — useful for frontend state restoration."""
    session = _session_store.get(conversation_id)
    if not session:
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": "Session not found or expired"},
        )
    return JSONResponse(content={
        "success": True,
        "data": {
            "conversation_id": conversation_id,
            "current_node": session.current_node,
            "target_role": session.target_role,
            "turn_count": session.turn_count,
            "history_length": len(session.history),
        }
    })