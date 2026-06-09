"""
main.py — SkillBridge AI Service

FastAPI application entry point.

Run with:
    uvicorn main:app --reload --port 8001

The backend Go service communicates with this on port 8001.
"""

import logging
from contextlib import asynccontextmanager

import asyncio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers.resume import router as resume_router
from routers.skill_gap import router as skill_gap_router
from routers.roadmap import router as roadmap_router
from routers.code_review import router as code_review_router
from routers.copilot import router as copilot_router
from core.config import get_qdrant_client, get_gemini_model, GEMINI_API_KEY, QDRANT_URL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup checks — verify all dependencies are reachable before accepting traffic."""
    logger.info("SkillBridge AI Service starting up...")

    # Check Gemini API key
    if not GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY environment variable not set")
        raise RuntimeError("GEMINI_API_KEY is required")

    # Check Qdrant connection
    try:
        client = get_qdrant_client()
        collections = client.get_collections()
        names = [c.name for c in collections.collections]
        if "role_skill_profiles" in names:
            info = client.get_collection("role_skill_profiles")
            logger.info(f"Qdrant OK — role_skill_profiles has {info.points_count} points")
        else:
            logger.warning("Qdrant connected but 'role_skill_profiles' collection not found — run the market pipeline first")
    except Exception as e:
        logger.error(f"Cannot connect to Qdrant at {QDRANT_URL}: {e}")
        raise RuntimeError(f"Qdrant unavailable: {e}")

    # Warm up Gemini model (first call takes longer due to auth)
    try:
        get_gemini_model()
        logger.info("Gemini model initialized OK")
    except Exception as e:
        logger.error(f"Gemini initialization failed: {e}")
        raise RuntimeError(f"Gemini unavailable: {e}")

    logger.info("All dependencies OK — AI service ready")

    # Start background task to clean up expired copilot sessions every 30 minutes
    async def session_cleanup_loop():
        while True:
            await asyncio.sleep(1800)  # 30 minutes
            from services.copilot import cleanup_expired_sessions
            cleanup_expired_sessions()

    asyncio.create_task(session_cleanup_loop())

    yield
    logger.info("SkillBridge AI Service shutting down")


app = FastAPI(
    title="SkillBridge AI Service",
    description="AI engines for resume analysis, skill gap detection, code review, and learning roadmaps",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(resume_router)
app.include_router(skill_gap_router)
app.include_router(roadmap_router)
app.include_router(code_review_router)
app.include_router(copilot_router)


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok", "service": "skillbridge-ai"}


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "SkillBridge AI Service",
        "version": "1.0.0",
        "endpoints": [
            "POST /v1/analyze-resume",
            "POST /v1/analyze-skill-gap",
            "POST /v1/generate-roadmap",
            "POST /v1/review-code  (SSE streaming)",
            "POST /v1/chat",
            "DELETE /v1/chat/{conversation_id}",
            "GET /v1/chat/{conversation_id}",
        ],
    }