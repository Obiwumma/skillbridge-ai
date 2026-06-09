"""
routers/roadmap.py — SkillBridge AI Service

POST /v1/generate-roadmap
"""

import time
import logging
import uuid
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from schemas.contracts import AIResponse, TargetRole, ExperienceLevel
from services.roadmap_generator import generate_roadmap_nodes
from core.config import GEMINI_MODEL

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["Roadmap Generation"])


class StageItem(BaseModel):
    stage: int
    label: str
    skills: list[str]
    reason: Optional[str] = ""


class RoadmapRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    missing_skills: list[str] = Field(..., min_length=1)
    experience_level: ExperienceLevel
    target_role: TargetRole
    # Forwarded from skill gap response — strongly preferred over flat list alone
    stages: Optional[list[StageItem]] = None


@router.post("/generate-roadmap")
async def generate_roadmap_endpoint(body: RoadmapRequest):
    start_time = time.time()
    req_id = body.request_id

    logger.info(
        f"[{req_id}] Roadmap request — user: {body.user_id}, "
        f"role: {body.target_role.value}, skills: {len(body.missing_skills)}, "
        f"stages provided: {body.stages is not None}"
    )

    try:
        stages_dict = [s.model_dump() for s in body.stages] if body.stages else None

        nodes = generate_roadmap_nodes(
            missing_skills=body.missing_skills,
            experience_level=body.experience_level.value,
            target_role=body.target_role.value,
            stages=stages_dict,
            request_id=req_id,
        )

        response = AIResponse.ok(
            request_id=req_id,
            data={"nodes": nodes},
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
    except Exception as e:
        logger.exception(f"[{req_id}] Unexpected error in roadmap generation")
        return JSONResponse(
            status_code=500,
            content=AIResponse.error(req_id, "INTERNAL_ERROR", "Roadmap generation failed unexpectedly"),
        )