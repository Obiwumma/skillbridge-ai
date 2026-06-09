"""
routers/resume.py — SkillBridge AI Service

POST /v1/analyze-resume

Accepts a CV file upload + form fields, runs the full analysis pipeline,
returns a contract-compliant response.

The backend contract says this MUST be async (queue-based) in production.
For the hackathon MVP we implement this as a standard POST endpoint.
The async wrapper (NATS/Redis queue consumer) can be added post-demo
without changing any of the core service logic.
"""

import time
import logging
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from fastapi.responses import JSONResponse

from schemas.contracts import (
    AIResponse,
    ResumeAnalysisRequest,
    TargetRole
)
from services.resume_analyzer import analyze_resume
from core.config import GEMINI_MODEL

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["Resume Analysis"])

# Temp directory for uploaded CV files
UPLOAD_DIR = Path("/tmp/skillbridge_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf"}
MAX_FILE_SIZE_MB = 10


@router.post(
    "/analyze-resume",
    summary="Analyze a candidate's CV against a target role",
    description="""
    Upload a CV (PDF or DOCX) and specify a target role.
    Returns extracted skills, missing skills with XAI explanations,
    and an employability score backed by real market data.

    target_role must be one of:
    - Frontend Engineer
    - Backend Engineer
    - Full Stack Engineer
    - AI/ML Engineer
    - Cloud/DevOps Engineer
    """,
)
async def analyze_resume_endpoint(
    file: UploadFile = File(..., description="CV file — PDF or DOCX only"),
    user_id: str = Form(..., description="User ID from the backend session"),
    target_role: TargetRole = Form(..., description="Target role — must be one of the enum values"),
    region: str = Form(default="global", description="User's region (optional)"),
    request_id: str = Form(default=None, description="Optional request ID for tracing"),
):
    start_time = time.time()
    req_id = request_id or str(uuid.uuid4())

    logger.info(f"[{req_id}] Resume analysis request — user: {user_id}, role: {target_role.value}")

    # ── Validate file ─────────────────────────────────────────────────────────
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=AIResponse.error(req_id, "INVALID_FILE", "No file provided"),
        )

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=AIResponse.error(
                req_id,
                "INVALID_FILE_TYPE",
                f"Only PDF and DOCX files are supported. Got: {file_ext}",
            ),
        )

    # Check file size
    file_bytes = await file.read()
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=AIResponse.error(
                req_id,
                "FILE_TOO_LARGE",
                f"File size {size_mb:.1f}MB exceeds the {MAX_FILE_SIZE_MB}MB limit",
            ),
        )

    # ── Save file temporarily ─────────────────────────────────────────────────
    temp_path = UPLOAD_DIR / f"{req_id}{file_ext}"
    try:
        with open(temp_path, "wb") as f:
            f.write(file_bytes)
        logger.info(f"[{req_id}] Saved CV to {temp_path} ({size_mb:.2f}MB)")

        # ── Run analysis ──────────────────────────────────────────────────────
        analysis_data = analyze_resume(
            file_path=str(temp_path),
            target_role=target_role.value,
            request_id=req_id,
            user_id=user_id,
        )

        # ── Build contract response ───────────────────────────────────────────
        response = AIResponse.ok(
            request_id=req_id,
            data=analysis_data.model_dump(),
            model=GEMINI_MODEL,
            start_time=start_time,
        )

        logger.info(
            f"[{req_id}] Response ready — score: {analysis_data.employability_score}, "
            f"gaps: {len(analysis_data.missing_skills)}, "
            f"time: {response.meta.processing_time_ms}ms"
        )

        return JSONResponse(content=response.model_dump())

    except ValueError as e:
        # Known validation errors (bad role, malformed CV, etc.)
        logger.warning(f"[{req_id}] Validation error: {e}")
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=AIResponse.error(req_id, "VALIDATION_ERROR", str(e)),
        )
    except RuntimeError as e:
        # Pipeline errors (Qdrant not reachable, role not found, etc.)
        logger.error(f"[{req_id}] Runtime error: {e}")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=AIResponse.error(req_id, "SERVICE_ERROR", str(e)),
        )
    except Exception as e:
        logger.exception(f"[{req_id}] Unexpected error during resume analysis")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=AIResponse.error(req_id, "INTERNAL_ERROR", "Resume analysis failed unexpectedly"),
        )
    finally:
        # Always clean up the temp file
        if temp_path.exists():
            temp_path.unlink()
            logger.debug(f"[{req_id}] Cleaned up temp file {temp_path}")