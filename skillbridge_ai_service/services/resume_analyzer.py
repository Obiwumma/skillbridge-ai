"""
services/resume_analyzer.py — SkillBridge AI Service

The core resume analysis engine. Given a CV file and a target role:
1. Extracts text and structure using Docling
2. Extracts structured candidate profile using Gemini
3. Fetches the target role's skill profile directly from Qdrant by point ID
4. Computes gap analysis and employability score
5. Generates XAI reasoning per gap using Gemini
6. Returns a contract-compliant response payload
"""

import json
import time
import logging
import re
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
import pdfplumber

from core.config import (
    get_qdrant_client,
    get_gemini_model,
    QDRANT_COLLECTION,
    ROLE_POINT_IDS,
    DISPLAY_TO_BUCKET,
    SCORE_WEIGHTS,
    SKILL_CATEGORIES,
    DEFAULT_SKILL_CATEGORY,
    GEMINI_MODEL,
)
from schemas.contracts import (
    ExperienceLevel,
    Priority,
    SkillItem,
    MissingSkill,
    EducationItem,
    ResumeAnalysisData,
)

logger = logging.getLogger(__name__)

# ── Gemini prompts ────────────────────────────────────────────────────────────

EXTRACTION_SYSTEM_PROMPT = """You are a resume parsing engine for an employability platform.
Extract structured data from resume text. Return ONLY valid JSON. No markdown, no explanation."""

EXTRACTION_PROMPT = """Extract the following from this resume. Return ONLY a JSON object:

{{
  "skills": ["skill1", "skill2"],
  "experience_level": "BEGINNER|INTERMEDIATE|ADVANCED",
  "years_experience": 0,
  "education": [
    {{"institution": "University Name", "degree": "BSc Computer Science"}}
  ],
  "current_job_title": "string or null",
  "summary_of_experience": "2-3 sentence summary of candidate background"
}}

Rules:
- skills: technical skills only — languages, frameworks, tools, platforms, databases
- Normalize: "ReactJS" → "react", "NodeJS" → "node.js", "Postgres" → "postgresql"
- Exclude soft skills (communication, teamwork, etc.)
- experience_level: BEGINNER (0-2 yrs), INTERMEDIATE (3-5 yrs), ADVANCED (6+ yrs)
- years_experience: integer, 0 if no experience listed
- education: only formal qualifications, not courses/certifications
- Return empty arrays if section not found, never null arrays

Resume text:
{resume_text}"""

XAI_PROMPT = """You are generating skill gap explanations for a job seekers platform.
For each missing skill below, write ONE concise sentence explaining why it matters
for the {role} role, using the market frequency data provided.

Be direct and specific. Reference the percentage. Avoid generic advice.
Return ONLY a JSON object mapping skill name to explanation string.

Missing skills with market data:
{skills_json}

Example output format:
{{
  "docker": "Docker is required in 71% of Backend Engineer postings, making it essential for most containerized deployment pipelines.",
  "kubernetes": "Kubernetes appears in 54% of Backend Engineer roles, particularly in companies running microservices at scale."
}}"""


# ── Step 1: Document extraction (Docling) ─────────────────────────────────────

def extract_text_from_cv(file_path: str) -> tuple[str, str]:
    """
    Extract full text from a CV using pdfplumber.
    Returns (full_text, markdown_text) tuple.
    """
    logger.info(f"Extracting text from: {file_path}")
    extracted_pages=[]

    try:
        with pdfplumber.open(file_path) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text:
                    extracted_pages.append(text)
                else:
                    logger.warning(f"No parseable character text found on page {page_idx} of {file_path}")
                    
        full_text = "\n\n".join(extracted_pages)
        logger.info(f"Extracted {len(full_text)} chars from CV using pdfplumber")
        
        # Since pdfplumber doesn't output markdown formatting structures like Docling,
        # we return the clean text for both variables to preserve downstream parameter mapping.
        return full_text, full_text
        
    except Exception as e:
        logger.error(f"pdfplumber failed to read file context at {file_path}: {e}")
        raise ValueError(f"Failed to process PDF text content extraction layer: {e}")


# ── Step 2: Candidate profile extraction (Gemini) ─────────────────────────────

def extract_candidate_profile(markdown_text: str) -> dict:
    """
    Send CV text to Gemini and extract a structured candidate profile.
    Returns raw dict — validation happens in the calling function.
    """
    client = get_gemini_model()
    prompt = EXTRACTION_PROMPT.format(resume_text=markdown_text[:6000])  # cap tokens

    try:
        response = client.models.generate_content(model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1)  # low temp for deterministic extraction
        )
        raw = response.text.strip()

        # Strip markdown fences if Gemini adds them despite the instruction
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

        profile = json.loads(raw)
        logger.info(f"Extracted {len(profile.get('skills', []))} skills from CV")
        return profile

    except json.JSONDecodeError as e:
        logger.error(f"Gemini returned invalid JSON for CV extraction: {e}")
        raise ValueError(f"CV extraction failed — could not parse Gemini response: {e}")
    except Exception as e:
        logger.error(f"Gemini extraction error: {e}")
        raise


# ── Step 3: Fetch role profile from Qdrant ────────────────────────────────────

def fetch_role_profile(target_role: str) -> dict:
    """
    Fetch the pre-computed role skill profile directly from Qdrant by point ID.
    target_role is the contract display name e.g. "Backend Engineer".

    Since target_role is required and must match a TargetRole enum value,
    this is a direct ID lookup — no vector search needed.
    """
    role_bucket = DISPLAY_TO_BUCKET.get(target_role)
    if not role_bucket:
        raise ValueError(f"Unknown target_role: '{target_role}'. Must be one of: {list(DISPLAY_TO_BUCKET.keys())}")

    point_id = ROLE_POINT_IDS.get(role_bucket)
    if not point_id:
        raise ValueError(f"No Qdrant point ID mapped for role bucket: '{role_bucket}'")

    client = get_qdrant_client()
    results = client.retrieve(
        collection_name=QDRANT_COLLECTION,
        ids=[point_id],
        with_payload=True,
    )

    if not results:
        raise RuntimeError(
            f"Role profile for '{target_role}' not found in Qdrant (point_id={point_id}). "
            "Has the market pipeline been run?"
        )

    payload = results[0].payload
    logger.info(
        f"Fetched role profile: {target_role} "
        f"({payload.get('total_listings_analyzed', 0)} listings analyzed)"
    )
    return payload


# ── Step 4: Gap analysis and scoring ──────────────────────────────────────────

def _normalize_skill(skill: str) -> str:
    """Lowercase and strip for consistent comparison."""
    return skill.lower().strip()


def _get_skill_category(skill: str) -> str:
    normalized = _normalize_skill(skill)
    return SKILL_CATEGORIES.get(normalized, DEFAULT_SKILL_CATEGORY)


def _map_experience_level(raw: str | None) -> ExperienceLevel:
    """Map any experience level string to contract enum. Defaults to BEGINNER."""
    if not raw:
        return ExperienceLevel.BEGINNER
    upper = raw.upper().strip()
    try:
        return ExperienceLevel(upper)
    except ValueError:
        # Fallback mapping
        fallbacks = {
            "JUNIOR": ExperienceLevel.BEGINNER,
            "ENTRY": ExperienceLevel.BEGINNER,
            "MID": ExperienceLevel.INTERMEDIATE,
            "SENIOR": ExperienceLevel.ADVANCED,
            "LEAD": ExperienceLevel.ADVANCED,
        }
        return fallbacks.get(upper, ExperienceLevel.BEGINNER)


def _compute_experience_match_score(
    candidate_level: ExperienceLevel,
    role_exp_distribution: dict,
) -> float:
    """
    Score how well the candidate's experience level matches the role's typical distribution.
    Returns 0.0 - 1.0.
    """
    level_value = {
        ExperienceLevel.BEGINNER:     1,
        ExperienceLevel.INTERMEDIATE: 2,
        ExperienceLevel.ADVANCED:     3,
    }
    candidate_val = level_value[candidate_level]

    # Compute weighted average expected level from distribution
    total_weight = 0.0
    weighted_sum = 0.0
    for level_str, pct in role_exp_distribution.items():
        try:
            lv = ExperienceLevel(level_str)
            weighted_sum += level_value[lv] * pct
            total_weight += pct
        except ValueError:
            continue

    if total_weight == 0:
        return 0.5  # neutral if no distribution data

    expected_val = weighted_sum / total_weight
    # Score: 1.0 if exact match, decreases with distance
    distance = abs(candidate_val - expected_val)
    return max(0.0, 1.0 - (distance * 0.4))


def compute_gap_analysis(
    candidate_skills: list[str],
    role_payload: dict,
) -> tuple[list[SkillItem], list[dict], float]:
    """
    Core gap analysis engine.

    Compares candidate skills against the role's skill_map from Qdrant.
    Returns:
        - skill_items: candidate's skills with category + confidence
        - gap_items: missing skills with market data (raw dicts, XAI added later)
        - raw_score: 0.0-1.0 before final scaling
    """
    skill_map: dict = role_payload.get("skill_map", {})
    top_required: list[str] = role_payload.get("top_required_skills", [])
    top_all: list[str] = role_payload.get("top_all_skills", [])
    exp_distribution: dict = role_payload.get("experience_distribution", {})

    # Normalize candidate skills for comparison
    candidate_normalized = {_normalize_skill(s) for s in candidate_skills if s}

    # Build SkillItems for candidate's skills
    skill_items: list[SkillItem] = []
    for skill in candidate_skills:
        if not skill:
            continue
        normalized = _normalize_skill(skill)
        # Confidence: higher if the skill appears in the role's known skill map
        in_role_map = normalized in skill_map
        in_top_required = normalized in [_normalize_skill(s) for s in top_required]
        confidence = 0.95 if in_top_required else (0.85 if in_role_map else 0.75)

        skill_items.append(SkillItem(
            name=skill.lower(),
            category=_get_skill_category(skill),
            confidence_score=confidence,
        ))

    # Identify gaps — skills in role's skill_map that candidate doesn't have
    # Focus on skills with at least LOW priority (required_frequency > 0)
    gap_items: list[dict] = []
    for skill_name, stats in skill_map.items():
        if _normalize_skill(skill_name) not in candidate_normalized:
            gap_items.append({
                "skill": skill_name,
                "market_importance": stats.get("market_importance", 0.0),
                "market_frequency": stats.get("required_frequency", 0.0),
                "affected_roles_pct": stats.get("affected_roles_pct", 0),
                "priority": stats.get("priority", "LOW"),
                "is_critical": stats.get("is_critical", False),
            })

    # Sort gaps by priority (CRITICAL first) then market_importance
    priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    gap_items.sort(key=lambda g: (
        priority_order.get(g["priority"], 3),
        -g["market_importance"],
    ))

    # ── Scoring ───────────────────────────────────────────────────────────────
    # Compute what percentage of each priority tier the candidate covers

    def coverage(priority: str) -> float:
        role_skills_at_priority = [
            s for s, d in skill_map.items() if d.get("priority") == priority
        ]
        if not role_skills_at_priority:
            return 1.0  # no skills at this level = full score for this tier
        candidate_has = sum(
            1 for s in role_skills_at_priority
            if _normalize_skill(s) in candidate_normalized
        )
        return candidate_has / len(role_skills_at_priority)

    # Breadth score — coverage of top_all_skills (includes nice-to-have)
    top_all_normalized = [_normalize_skill(s) for s in top_all]
    breadth = sum(1 for s in top_all_normalized if s in candidate_normalized) / max(len(top_all_normalized), 1)

    raw_score = (
        coverage("CRITICAL") * SCORE_WEIGHTS["critical_skills_present"] +
        coverage("HIGH")     * SCORE_WEIGHTS["high_skills_present"] +
        coverage("MEDIUM")   * SCORE_WEIGHTS["medium_skills_present"] +
        breadth              * SCORE_WEIGHTS["skills_breadth"]
        # experience_level_match is added in the calling function
    )

    return skill_items, gap_items, raw_score


# ── Step 5: XAI reasoning generation ─────────────────────────────────────────

def generate_xai_reasoning(
    gap_items: list[dict],
    target_role: str,
) -> dict[str, str]:
    """
    Generate one XAI explanation sentence per missing skill using Gemini.
    Only generates for HIGH and CRITICAL gaps to keep costs low.
    LOW and MEDIUM gaps get template-generated explanations.

    Returns dict mapping skill_name → explanation_string.
    """
    # Split gaps into LLM-generated vs template-generated
    llm_gaps = [g for g in gap_items if g["priority"] in ("HIGH", "CRITICAL")][:10]
    template_gaps = [g for g in gap_items if g["priority"] in ("LOW", "MEDIUM")]

    reasoning: dict[str, str] = {}

    # Template explanations for LOW/MEDIUM — saves Gemini calls
    for gap in template_gaps:
        pct = gap["affected_roles_pct"]
        skill = gap["skill"]
        priority = gap["priority"]
        if priority == "MEDIUM":
            reasoning[skill] = (
                f"{skill.title()} appears in {pct}% of {target_role} postings "
                f"and would meaningfully strengthen your profile."
            )
        else:
            reasoning[skill] = (
                f"{skill.title()} is listed in {pct}% of {target_role} roles "
                f"and could complement your existing skill set."
            )

    # Gemini explanations for HIGH/CRITICAL gaps
    if llm_gaps:
        client = get_gemini_model()
        skills_json = json.dumps([
            {
                "skill": g["skill"],
                "market_frequency_pct": g["affected_roles_pct"],
                "priority": g["priority"],
            }
            for g in llm_gaps
        ], indent=2)

        prompt = XAI_PROMPT.format(role=target_role, skills_json=skills_json)

        try:
            response = client.models.generate_content(model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature= 0.3),
            )
            raw = response.text.strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)

            llm_reasoning = json.loads(raw)
            reasoning.update(llm_reasoning)

        except Exception as e:
            logger.warning(f"XAI Gemini call failed, falling back to templates: {e}")
            # Fallback to template for high/critical gaps
            for gap in llm_gaps:
                pct = gap["affected_roles_pct"]
                skill = gap["skill"]
                reasoning[skill] = (
                    f"{skill.title()} is required in {pct}% of {target_role} postings "
                    f"and is considered {gap['priority'].lower()} priority for this role."
                )

    return reasoning


# ── Main analyzer entry point ─────────────────────────────────────────────────

def analyze_resume(
    file_path: str,
    target_role: str,
    request_id: str,
    user_id: str,
) -> ResumeAnalysisData:
    """
    Full resume analysis pipeline.

    Args:
        file_path:   Path to the uploaded CV file (PDF or DOCX)
        target_role: Contract display name e.g. "Backend Engineer" (required)
        request_id:  From the incoming request
        user_id:     From the incoming request

    Returns:
        ResumeAnalysisData — ready to be wrapped in AIResponse and returned
    """
    start = time.time()
    logger.info(f"[{request_id}] Starting resume analysis — role: {target_role}, user: {user_id}")

    # ── Step 1: Extract CV text ───────────────────────────────────────────────
    _, markdown_text = extract_text_from_cv(file_path)

    # ── Step 2: Extract candidate profile ────────────────────────────────────
    profile = extract_candidate_profile(markdown_text)

    candidate_skills: list[str] = profile.get("skills", [])
    experience_level = _map_experience_level(profile.get("experience_level"))
    education_raw: list[dict] = profile.get("education", [])
    years_exp: int = profile.get("years_experience", 0)
    summary_of_exp: str = profile.get("summary_of_experience", "")

    logger.info(f"[{request_id}] Candidate has {len(candidate_skills)} skills, level: {experience_level}")

    # ── Step 3: Fetch role profile from Qdrant ────────────────────────────────
    role_payload = fetch_role_profile(target_role)

    # ── Step 4: Gap analysis + scoring ───────────────────────────────────────
    skill_items, gap_items, raw_score = compute_gap_analysis(candidate_skills, role_payload)

    # Add experience level match to score
    exp_match = _compute_experience_match_score(
        experience_level,
        role_payload.get("experience_distribution", {}),
    )
    final_score_float = raw_score + (exp_match * SCORE_WEIGHTS["experience_level_match"])
    employability_score = min(100, max(0, round(final_score_float * 100)))

    logger.info(f"[{request_id}] Score: {employability_score} | Gaps: {len(gap_items)}")

    # ── Step 5: Generate XAI reasoning ───────────────────────────────────────
    reasoning_map = generate_xai_reasoning(gap_items, target_role)

    # ── Step 6: Build contract-compliant response ─────────────────────────────

    # Build MissingSkill objects — top 10 gaps only (frontend doesn't need all)
    missing_skills: list[MissingSkill] = []
    for gap in gap_items[:10]:
        skill = gap["skill"]
        missing_skills.append(MissingSkill(
            name=skill,
            market_importance=gap["market_importance"],
            market_frequency=gap["market_frequency"],
            affected_roles_pct=gap["affected_roles_pct"],
            reasoning=reasoning_map.get(skill, f"{skill.title()} is relevant for {target_role} roles."),
            priority=Priority(gap["priority"]),
        ))

    # Build education items
    education: list[EducationItem] = [
        EducationItem(
            institution=edu.get("institution", ""),
            degree=edu.get("degree", ""),
        )
        for edu in education_raw
        if edu.get("institution") or edu.get("degree")
    ]

    # Summary: prefer Gemini's extracted summary, fallback to generated one
    total_role_skills = len(role_payload.get("skill_map", {}))
    matched_count = total_role_skills - len(gap_items)

    summary = summary_of_exp if summary_of_exp else (
        f"Profile analyzed against {total_role_skills} skills required for {target_role}. "
        f"Candidate matches {matched_count} skills with an employability score of {employability_score}%."
    )

    elapsed_ms = int((time.time() - start) * 1000)
    logger.info(f"[{request_id}] Analysis complete in {elapsed_ms}ms")

    return ResumeAnalysisData(
        skills=skill_items,
        missing_skills=missing_skills,
        education=education,
        experience_level=experience_level,
        employability_score=employability_score,
        summary=summary,
        target_role=target_role,
        total_role_skills_analyzed=total_role_skills,
        matched_skills_count=matched_count,
    )