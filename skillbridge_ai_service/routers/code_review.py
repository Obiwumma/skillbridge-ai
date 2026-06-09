"""
routers/code_review.py — SkillBridge AI Service

POST /v1/review-code

Streams the code review as Server-Sent Events (SSE).

SSE event types:
  data: <chunk>          — streaming narrative text chunks (render live)
  event: complete        — final structured JSON payload (issues[], strengths[], etc.)
  event: error           — error payload if review fails

Frontend consumption pattern:
  const es = new EventSource('/v1/review-code');  // or fetch with ReadableStream
  es.onmessage = (e) => appendToDisplay(e.data);
  es.addEventListener('complete', (e) => {
    const result = JSON.parse(e.data);
    renderStructuredReview(result.data);
  });
"""

import uuid
import logging
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from services.code_reviewer import stream_code_review

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["Code Review"])

SUPPORTED_LANGUAGES = {
    "javascript", "typescript", "python", "java", "go",
    "rust", "cpp", "c", "csharp", "php", "ruby", "swift",
    "kotlin", "sql", "bash", "html", "css",
}


class CodeReviewRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    language: str
    task_prompt: str
    code: str
    execution_output: Optional[str] = ""


@router.post(
    "/review-code",
    summary="Stream a code review for a Zen Workspace submission",
    responses={
        200: {"description": "SSE stream of review chunks + final structured payload"},
    }
)
async def review_code_endpoint(body: CodeReviewRequest):
    req_id = body.request_id

    # Normalize language
    language = body.language.lower().strip()
    if language not in SUPPORTED_LANGUAGES:
        logger.warning(f"[{req_id}] Unknown language '{language}' — proceeding anyway")

    logger.info(f"[{req_id}] Code review — user: {body.user_id}, language: {language}")

    return StreamingResponse(
        stream_code_review(
            language=language,
            task_prompt=body.task_prompt,
            code=body.code,
            execution_output=body.execution_output or "",
            request_id=req_id,
        ),
        media_type="text/event-stream",
        headers={
            # Required headers for SSE
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disables Nginx buffering — critical for real-time streaming
        },
    )