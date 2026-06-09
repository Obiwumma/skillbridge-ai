"""
routers/skill_gap.py — SkillBridge AI Service

POST /v1/analyze-skill-gap

Standard JSON POST — no file upload needed.
Takes current_skills[] + target_role, returns prioritized gaps
with a dependency-aware learning order and stage groupings.
"""

import time
import logging
import uuid

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional

from schemas.contracts import AIResponse, TargetRole
from services.skill_gap_analyzer import analyze_skill_gap
from core.config import GEMINI_MODEL

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["Skill Gap Analysis"])


class SkillGapRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    current_skills: list[str] = Field(..., min_length=1)
    target_role: TargetRole                # required — same enum as resume analyzer
    region: Optional[str] = "global"


@router.post("/analyze-skill-gap")
async def analyze_skill_gap_endpoint(body: SkillGapRequest):
    start_time = time.time()
    req_id = body.request_id

    logger.info(f"[{req_id}] Skill gap request — user: {body.user_id}, role: {body.target_role.value}")

    try:
        data = analyze_skill_gap(
            current_skills=body.current_skills,
            target_role=body.target_role.value,
            request_id=req_id,
        )

        response = AIResponse.ok(
            request_id=req_id,
            data=data,
            model=GEMINI_MODEL,
            start_time=start_time,
        )
        return JSONResponse(content=response.model_dump())

    except ValueError as e:
        logger.warning(f"[{req_id}] Validation error: {e}")
        return JSONResponse(
            status_code=422,
            content=AIResponse.error(req_id, "VALIDATION_ERROR", str(e)),
        )
    except RuntimeError as e:
        logger.error(f"[{req_id}] Runtime error: {e}")
        return JSONResponse(
            status_code=503,
            content=AIResponse.error(req_id, "SERVICE_ERROR", str(e)),
        )
    except Exception as e:
        logger.exception(f"[{req_id}] Unexpected error in skill gap analysis")
        return JSONResponse(
            status_code=500,
            content=AIResponse.error(req_id, "INTERNAL_ERROR", "Skill gap analysis failed unexpectedly"),
        )