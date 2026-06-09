"""
schemas/contracts.py — SkillBridge AI Service

Pydantic models that mirror the backend API contracts exactly.
Every AI service response MUST be built from these models.
The backend validates against these schemas and rejects anything that doesn't conform.

Contract version: 1.0
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional
from enum import Enum
import time
import uuid


# ── Enums (must match backend contract exactly) ───────────────────────────────

class ExperienceLevel(str, Enum):
    BEGINNER     = "BEGINNER"
    INTERMEDIATE = "INTERMEDIATE"
    ADVANCED     = "ADVANCED"


class Priority(str, Enum):
    LOW      = "LOW"
    MEDIUM   = "MEDIUM"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"


class TargetRole(str, Enum):
    """
    Canonical role values the frontend presents as options.
    User MUST choose one — target_role is required on every resume analysis request.
    Maps 1:1 to pipeline role buckets via DISPLAY_TO_ROLE_BUCKET in jsearch.py.
    """
    FRONTEND_ENGINEER    = "Frontend Engineer"
    BACKEND_ENGINEER     = "Backend Engineer"
    FULLSTACK_ENGINEER   = "Full Stack Engineer"
    AI_ML_ENGINEER       = "AI/ML Engineer"
    CLOUD_DEVOPS_ENGINEER = "Cloud/DevOps Engineer"


# ── Global response envelope ──────────────────────────────────────────────────

class AIMeta(BaseModel):
    model: str
    processing_time_ms: int


class AIResponse(BaseModel):
    success: bool
    request_id: str
    data: dict
    meta: AIMeta

    @classmethod
    def ok(cls, request_id: str, data: dict, model: str, start_time: float) -> "AIResponse":
        return cls(
            success=True,
            request_id=request_id,
            data=data,
            meta=AIMeta(
                model=model,
                processing_time_ms=int((time.time() - start_time) * 1000),
            ),
        )

    @classmethod
    def error(cls, request_id: str, code: str, message: str) -> dict:
        return {
            "success": False,
            "request_id": request_id,
            "error": {"code": code, "message": message},
        }


# ── Resume analysis schemas ───────────────────────────────────────────────────

class SkillItem(BaseModel):
    name: str
    category: str                          # "frontend" | "backend" | "devops" | "ai_ml" | "general"
    confidence_score: float = Field(ge=0.0, le=1.0)


class MissingSkill(BaseModel):
    name: str
    market_importance: float = Field(ge=0.0, le=1.0)  # = required_frequency from pipeline
    market_frequency: float = Field(ge=0.0, le=1.0)   # same value, explicit alias
    affected_roles_pct: int = Field(ge=0, le=100)      # integer percentage for XAI display
    reasoning: str                                      # XAI explanation sentence
    priority: Priority                                  # LOW | MEDIUM | HIGH | CRITICAL


class EducationItem(BaseModel):
    institution: str
    degree: str


class ResumeAnalysisData(BaseModel):
    skills: list[SkillItem]
    missing_skills: list[MissingSkill]
    education: list[EducationItem]
    experience_level: ExperienceLevel
    employability_score: int = Field(ge=0, le=100)
    summary: str
    # Extended fields beyond base contract — propose these to backend dev
    target_role: str                       # echo back the role analyzed against
    total_role_skills_analyzed: int        # how many skills the role requires (transparency)
    matched_skills_count: int              # how many the candidate has


# ── Resume analysis request ───────────────────────────────────────────────────

class ResumeAnalysisRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    target_role: TargetRole                # REQUIRED — no default, no Optional
    region: Optional[str] = "global"