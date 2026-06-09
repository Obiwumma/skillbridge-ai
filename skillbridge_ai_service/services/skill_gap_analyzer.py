"""
services/skill_gap_analyzer.py — SkillBridge AI Service

Standalone skill gap analysis engine.
Reuses fetch_role_profile and compute_gap_analysis from resume_analyzer.py.
The only unique logic here is the Gemini-powered learning order generation.
"""

import json
import logging
import re
from typing import Optional
from core.config import GEMINI_MODEL
from google import genai
from google.genai import types
from core.config import get_gemini_model
from services.resume_analyzer import fetch_role_profile, compute_gap_analysis

logger = logging.getLogger(__name__)

# ── Prompt ────────────────────────────────────────────────────────────────────

LEARNING_ORDER_PROMPT = """You are a technical curriculum designer for a developer upskilling platform.

A candidate targeting the role of {role} is missing the following skills.
Each skill includes its market priority and how often it appears in real job postings.

Your task:
1. Order these skills into the optimal learning sequence
2. Account for BOTH market priority AND technical dependencies
   (e.g. Docker must come before Kubernetes, SQL before an ORM, JavaScript before React)
3. Group skills that can be learned in parallel under the same "stage"

Return ONLY a JSON object in this exact format:
{{
  "ordered_skills": ["skill1", "skill2", "skill3"],
  "stages": [
    {{
      "stage": 1,
      "label": "Foundation",
      "skills": ["skill1", "skill2"],
      "reason": "These are prerequisites for everything else in this role."
    }},
    {{
      "stage": 2,
      "label": "Core Tools",
      "skills": ["skill3"],
      "reason": "Builds directly on stage 1 knowledge."
    }}
  ]
}}

Rules:
- ordered_skills: flat list, highest priority and lowest dependency first
- stages: logical groupings for the roadmap UI (2-4 stages max)
- reason: one sentence explaining why these skills belong at this stage
- Keep skill names exactly as given — do not rename or normalize

Missing skills for {role}:
{skills_json}"""


# ── Core service ──────────────────────────────────────────────────────────────

def _build_skills_input(gap_items: list[dict]) -> str:
    """Format gap items for the Gemini prompt."""
    return json.dumps([
        {
            "skill": g["skill"],
            "priority": g["priority"],
            "market_frequency_pct": g["affected_roles_pct"],
        }
        for g in gap_items
    ], indent=2)


def generate_learning_order(
    gap_items: list[dict],
    target_role: str,
) -> tuple[list[str], list[dict]]:
    """
    Send gap list to Gemini to get dependency-aware learning order + stages.
    Returns (ordered_skills[], stages[])
    Falls back to priority-sorted order if Gemini call fails.
    """
    if not gap_items:
        return [], []

    client = get_gemini_model()
    prompt = LEARNING_ORDER_PROMPT.format(
        role=target_role,
        skills_json=_build_skills_input(gap_items),
    )

    try:
        response = client.models.generate_content(model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        raw = response.text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

        result = json.loads(raw)
        ordered = result.get("ordered_skills", [])
        stages = result.get("stages", [])

        logger.info(f"Learning order generated: {len(ordered)} skills across {len(stages)} stages")
        return ordered, stages

    except Exception as e:
        logger.warning(f"Gemini learning order failed, falling back to priority sort: {e}")
        # Fallback: sort by priority then market frequency
        priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
        sorted_gaps = sorted(
            gap_items,
            key=lambda g: (priority_order.get(g["priority"], 3), -g["market_importance"]),
        )
        return [g["skill"] for g in sorted_gaps], []


def analyze_skill_gap(
    current_skills: list[str],
    target_role: str,
    request_id: str,
) -> dict:
    """
    Main skill gap analysis entry point.

    Args:
        current_skills: skills the candidate currently has
        target_role:    contract display name e.g. "Backend Engineer"
        request_id:     for logging

    Returns:
        dict matching the contract's data payload — gaps[] + recommended_learning_order[]
        plus stages[] as an extended field for the roadmap engine
    """
    logger.info(f"[{request_id}] Skill gap analysis — role: {target_role}, skills: {len(current_skills)}")

    # Fetch role profile from Qdrant (direct point ID lookup)
    role_payload = fetch_role_profile(target_role)

    # Compute gaps — reuse resume_analyzer logic directly
    _, gap_items, _ = compute_gap_analysis(current_skills, role_payload)

    if not gap_items:
        logger.info(f"[{request_id}] No gaps found — candidate covers all tracked role skills")
        return {
            "gaps": [],
            "recommended_learning_order": [],
            "stages": [],
            "total_gaps": 0,
            "target_role": target_role,
        }

    # Generate dependency-aware learning order
    ordered_skills, stages = generate_learning_order(gap_items, target_role)

    # Build contract-compliant gaps array
    # Map gap_items back using ordered_skills for consistent ordering
    skill_to_gap = {g["skill"]: g for g in gap_items}
    gaps = []
    for skill in ordered_skills:
        gap = skill_to_gap.get(skill)
        if not gap:
            continue
        gaps.append({
            "skill": gap["skill"],
            "priority": gap["priority"],
            "market_demand_score": gap["market_importance"],   # contract field name
            "reasoning": (
                f"Required in {gap['affected_roles_pct']}% of {target_role} postings."
            ),
        })

    # Include any gaps Gemini didn't include in ordered_skills
    ordered_set = set(ordered_skills)
    for gap in gap_items:
        if gap["skill"] not in ordered_set:
            gaps.append({
                "skill": gap["skill"],
                "priority": gap["priority"],
                "market_demand_score": gap["market_importance"],
                "reasoning": f"Required in {gap['affected_roles_pct']}% of {target_role} postings.",
            })

    logger.info(f"[{request_id}] Gap analysis complete — {len(gaps)} gaps, {len(stages)} stages")

    return {
        "gaps": gaps,
        "recommended_learning_order": ordered_skills,
        # Extended field — not in base contract but useful for roadmap generation
        "stages": stages,
        "total_gaps": len(gaps),
        "target_role": target_role,
    }