"""
core/config.py — SkillBridge AI Service

Shared config, client initialization, and constants.
All services import from here — no scattered API keys.
"""

import os
from google import genai
from qdrant_client import QdrantClient
from google.genai import types
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()


# ── API keys / connection strings ─────────────────────────────────────────────
# Set these as environment variables. Never hardcode.

GEMINI_API_KEY   = os.getenv("GEMINI_API_KEY")
QDRANT_URL       = os.getenv("QDRANT_URL")
POSTGRES_DSN     = os.getenv("POSTGRES_DSN", "postgresql://postgres:5432@localhost:5432/skillbridge")

# ── Model names ───────────────────────────────────────────────────────────────

GEMINI_MODEL           = "gemini-2.5-flash-lite"       # generation
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"  # 768-dim embeddings
EMBEDDING_DIMENSION    = 768

# ── Qdrant collection ─────────────────────────────────────────────────────────

QDRANT_COLLECTION = "role_skill_profiles"

# Role bucket → Qdrant point ID (must match qdrant_writer.py ROLE_ID_MAP)
ROLE_POINT_IDS: dict[str, int] = {
    "frontend_engineer":    1,
    "backend_engineer":     2,
    "fullstack_engineer":   3,
    "ai_ml_engineer":       4,
    "cloud_devops_engineer": 5,
}

# ── Role name mappings ────────────────────────────────────────────────────────
# Contract display name → internal snake_case bucket
# Must stay in sync with scrapers/jsearch.py DISPLAY_TO_ROLE_BUCKET

DISPLAY_TO_BUCKET: dict[str, str] = {
    "Frontend Engineer":      "frontend_engineer",
    "Backend Engineer":       "backend_engineer",
    "Full Stack Engineer":    "fullstack_engineer",
    "AI/ML Engineer":         "ai_ml_engineer",
    "Cloud/DevOps Engineer":  "cloud_devops_engineer",
}

BUCKET_TO_DISPLAY: dict[str, str] = {v: k for k, v in DISPLAY_TO_BUCKET.items()}

# ── Scoring weights ───────────────────────────────────────────────────────────
# Used in the employability score calculation.
# Weights must sum to 1.0

SCORE_WEIGHTS = {
    "critical_skills_present":  0.40,   # skills with priority CRITICAL that candidate has
    "high_skills_present":      0.25,   # skills with priority HIGH
    "medium_skills_present":    0.15,   # skills with priority MEDIUM
    "experience_level_match":   0.12,   # candidate exp level vs role typical exp level
    "skills_breadth":           0.08,   # general coverage of the role's top_all_skills
}

# ── Skill categories ──────────────────────────────────────────────────────────
# Used to assign category to extracted candidate skills

SKILL_CATEGORIES: dict[str, str] = {
    # Frontend
    "react": "frontend", "vue": "frontend", "angular": "frontend",
    "html": "frontend", "css": "frontend", "typescript": "frontend",
    "javascript": "frontend", "next.js": "frontend", "tailwind": "frontend",
    "redux": "frontend", "webpack": "frontend", "sass": "frontend",
    # Backend
    "python": "backend", "node.js": "backend", "java": "backend",
    "go": "backend", "rust": "backend", "django": "backend",
    "fastapi": "backend", "express": "backend", "spring": "backend",
    "postgresql": "backend", "mysql": "backend", "mongodb": "backend",
    "redis": "backend", "rest api": "backend", "graphql": "backend",
    # DevOps / Cloud
    "docker": "devops", "kubernetes": "devops", "aws": "devops",
    "gcp": "devops", "azure": "devops", "terraform": "devops",
    "ci/cd": "devops", "github actions": "devops", "linux": "devops",
    "nginx": "devops", "ansible": "devops",
    # AI/ML
    "pytorch": "ai_ml", "tensorflow": "ai_ml", "scikit-learn": "ai_ml",
    "pandas": "ai_ml", "numpy": "ai_ml", "hugging face": "ai_ml",
    "langchain": "ai_ml", "openai": "ai_ml", "nlp": "ai_ml",
    "computer vision": "ai_ml", "mlops": "ai_ml",
}

DEFAULT_SKILL_CATEGORY = "general"


# ── Singleton clients ─────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    client= QdrantClient(url= os.getenv("QDRANT_URL"), api_key=os.getenv("qdrant_api_key"))
    return client


@lru_cache(maxsize=1)
def get_gemini_model() -> genai.Client:
    client = genai.Client(api_key=GEMINI_API_KEY)
    return client


def get_embedding(text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
    """
    Generate a Gemini embedding.
    task_type="retrieval_query" for queries (resume skills)
    task_type="retrieval_document" for stored docs (role profiles)
    """
    client=genai.Client(api_key=GEMINI_API_KEY)
    result = client.models.embed_content(
        model=GEMINI_EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type)
    )
    return result.embedding.values

# return result.embeddings[0].values