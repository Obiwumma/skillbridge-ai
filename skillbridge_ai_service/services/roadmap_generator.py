"""
services/roadmap_generator.py — SkillBridge AI Service

Generates an adaptive, graph-based learning roadmap from skill gaps.

Backend owns: node_id (UUID), xp_reward, estimated_hours, difficulty
AI service owns: title, description, required_skills (prerequisites), unlocks[]

Input: missing_skills[] + stages[] from skill gap response + experience_level
Output: nodes[] with content and dependency graph structure
"""

import json
import logging
import re
from google.genai import types
from core.config import get_gemini_model, GEMINI_MODEL

logger = logging.getLogger(__name__)

# ── Prompt ────────────────────────────────────────────────────────────────────

ROADMAP_PROMPT = """You are a technical curriculum designer generating a learning roadmap for a developer platform.

Candidate level: {experience_level}
Target role: {target_role}

The skills are already grouped into ordered stages below.
For each skill, generate a learning node with a title, description, and dependency links.

Rules:
- title: short, action-oriented (e.g. "Docker Fundamentals", "Building REST APIs with Node.js")
- description: 1-2 sentences. What the candidate will learn and why it matters for the role.
  Make it specific to the skill — not generic filler.
- prerequisites: list of skill names (from the same input list) that must be completed BEFORE this node.
  Use exact skill names as given. Empty array if this is a foundation skill.
- A skill in stage N can only have prerequisites from stages 1 to N-1.
- Foundation stage skills (stage 1) always have empty prerequisites.

Return ONLY a JSON array of node objects, one per skill, in learning order:
[
  {{
    "skill": "docker",
    "title": "Docker Fundamentals",
    "description": "Master containerization by building and running Docker images. Essential for deploying backend services in modern engineering teams.",
    "prerequisites": []
  }},
  {{
    "skill": "kubernetes",
    "title": "Kubernetes for Backend Engineers",
    "description": "Learn to orchestrate containerized services with Kubernetes. Builds directly on Docker knowledge to handle production-scale deployments.",
    "prerequisites": ["docker"]
  }}
]

Skill stages for {target_role}:
{stages_json}"""


ROADMAP_PROMPT_NO_STAGES = """You are a technical curriculum designer generating a learning roadmap for a developer platform.

Candidate level: {experience_level}
Target role: {target_role}

For each skill below, generate a learning node with title, description, and dependency links.
Order them from foundational to advanced, accounting for technical dependencies.

Rules:
- title: short, action-oriented
- description: 1-2 sentences specific to the skill and role
- prerequisites: list of skill names from the input that must come before this node
- Foundation skills have empty prerequisites

Return ONLY a JSON array:
[
  {{
    "skill": "skill_name",
    "title": "Node Title",
    "description": "What they will learn and why it matters.",
    "prerequisites": []
  }}
]

Skills to cover:
{skills_json}"""


# ── Core service ──────────────────────────────────────────────────────────────

def _build_unlocks_map(nodes: list[dict]) -> dict[str, list[str]]:
    """
    Derive unlocks[] from prerequisites[].
    If node B has prerequisite A, then A unlocks B.
    Returns dict mapping skill → list of skills it unlocks.
    """
    unlocks: dict[str, list[str]] = {n["skill"]: [] for n in nodes}
    for node in nodes:
        for prereq in node.get("prerequisites", []):
            if prereq in unlocks:
                unlocks[prereq].append(node["skill"])
    return unlocks


def generate_roadmap_nodes(
    missing_skills: list[str],
    experience_level: str,
    target_role: str,
    stages: list[dict] | None,
    request_id: str,
) -> list[dict]:
    """
    Generate roadmap node content using Gemini.

    Args:
        missing_skills:   flat list of skill names to cover
        experience_level: BEGINNER | INTERMEDIATE | ADVANCED
        target_role:      contract display name e.g. "Backend Engineer"
        stages:           stage groupings from skill gap response (optional but preferred)
        request_id:       for logging

    Returns:
        List of node dicts ready for the contract response.
        Backend will add node_id, xp_reward, estimated_hours, difficulty.
    """
    if not missing_skills:
        logger.info(f"[{request_id}] No missing skills — empty roadmap")
        return []

    client = get_gemini_model()

    # Build prompt based on whether stages are available
    if stages:
        stages_json = json.dumps(stages, indent=2)
        prompt = ROADMAP_PROMPT.format(
            experience_level=experience_level,
            target_role=target_role,
            stages_json=stages_json,
        )
        logger.info(f"[{request_id}] Generating roadmap with {len(stages)} stages, {len(missing_skills)} skills")
    else:
        skills_json = json.dumps(missing_skills, indent=2)
        prompt = ROADMAP_PROMPT_NO_STAGES.format(
            experience_level=experience_level,
            target_role=target_role,
            skills_json=skills_json,
        )
        logger.info(f"[{request_id}] Generating roadmap from flat skill list ({len(missing_skills)} skills)")

    try:
        response = client.models.generate_content(model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.3)
        )
        raw = response.text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)

        nodes_raw: list[dict] = json.loads(raw)

    except json.JSONDecodeError as e:
        logger.error(f"[{request_id}] Gemini returned invalid JSON for roadmap: {e}")
        raise ValueError(f"Roadmap generation failed — could not parse Gemini response: {e}")
    except Exception as e:
        logger.error(f"[{request_id}] Gemini error during roadmap generation: {e}")
        raise

    # Build unlocks map from prerequisites
    unlocks_map = _build_unlocks_map(nodes_raw)

    # Assemble final nodes — backend fills node_id, xp_reward, estimated_hours, difficulty
    nodes = []
    for node in nodes_raw:
        skill = node.get("skill", "")
        nodes.append({
            # Content fields — AI service responsibility
            "skill": skill,
            "title": node.get("title", skill.title()),
            "description": node.get("description", ""),
            "prerequisites": node.get("prerequisites", []),
            "unlocks": unlocks_map.get(skill, []),
            # Metadata placeholders — backend fills these
            "node_id": None,
            "xp_reward": None,
            "estimated_hours": None,
            "difficulty": None,
        })

    logger.info(f"[{request_id}] Generated {len(nodes)} roadmap nodes")
    return nodes