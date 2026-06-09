"""
services/code_reviewer.py — SkillBridge AI Service

Reviews candidate code from the Zen Workspace (roadmap learning nodes).

Analysis covers:
- Architecture quality
- Security vulnerabilities
- Maintainability
- Correctness against the task prompt
- Coding standards

NOT just syntax — deep review like a senior engineer.

Streaming: yields SSE chunks of narrative review text, then emits
a final 'complete' event with the full structured JSON payload.
Backend owns score computation from the returned issues[].
"""

import json
import logging
import re
from typing import AsyncGenerator

from google import genai

from core.config import get_gemini_model, GEMINI_MODEL
from google.genai import types
logger = logging.getLogger(__name__)

# ── Prompts ───────────────────────────────────────────────────────────────────

REVIEW_SYSTEM_PROMPT = """You are a senior software engineer performing a thorough code review 
for a developer learning platform. Your reviews are direct, specific, and educational.
You focus on real engineering concerns — not generic advice."""

REVIEW_PROMPT = """Review the following code submission.

TASK THE CANDIDATE WAS GIVEN:
{task_prompt}

LANGUAGE: {language}

CANDIDATE'S CODE:
{code}

EXECUTION OUTPUT (stdout/stderr from Judge0):
{execution_output}

Perform a thorough code review covering:
1. CORRECTNESS — Does the code actually solve the task? Does the execution output confirm this?
2. SECURITY — Hardcoded secrets, injection vulnerabilities, missing auth checks, unsafe practices
3. ARCHITECTURE — Separation of concerns, error handling, code organization
4. MAINTAINABILITY — Naming clarity, code duplication, complexity
5. STANDARDS — Language-specific best practices for {language}

Return your response as a JSON object with this exact structure:
{{
  "strengths": [
    "Specific thing done well (be concrete, reference actual code patterns)"
  ],
  "issues": [
    {{
      "severity": "CRITICAL|HIGH|MEDIUM|LOW",
      "category": "security|architecture|correctness|maintainability|standards",
      "message": "Specific issue description",
      "line_hint": "Brief reference to where in the code (e.g. 'JWT secret on line ~12')"
    }}
  ],
  "recommendations": [
    "Specific, actionable improvement suggestion"
  ],
  "summary": "2-3 sentence overall assessment. Be direct. Mention the most critical finding."
}}

Severity guide:
- CRITICAL: Security vulnerability, broken functionality, data loss risk
- HIGH: Significant architectural flaw, missing error handling on critical path
- MEDIUM: Maintainability concern, suboptimal pattern
- LOW: Style, minor improvements, nice-to-haves

If execution_output is empty or not provided, review the code on its own merits without commenting on runtime behavior.
Return ONLY the JSON object. No markdown, no preamble."""


# ── Streaming generator ───────────────────────────────────────────────────────

async def stream_code_review(
    language: str,
    task_prompt: str,
    code: str,
    execution_output: str,
    request_id: str,
) -> AsyncGenerator[str, None]:
    """
    Async generator that yields SSE-formatted chunks.

    SSE format:
        data: <text chunk>\n\n          ← streaming narrative chunks
        event: complete\ndata: <json>\n\n  ← final structured payload

    Frontend:
        - Renders 'data' events as live streaming text
        - On 'event: complete', parses the JSON for structured issues/strengths display
    """
    logger.info(f"[{request_id}] Starting streaming code review — language: {language}")

    client = get_gemini_model()
    prompt = REVIEW_PROMPT.format(
        task_prompt=task_prompt,
        language=language,
        code=code[:8000],  # cap to avoid token overflow on large submissions
        execution_output=execution_output[:2000] if execution_output else "No execution output provided.",
    )

    full_response = ""

    try:
        # Stream Gemini response
        response_stream = client.models.generate_content_stream(
            model="gemini-2.5-flash",
            contents=prompt,
            config= types.GenerateContentConfig(temperature=0.2)
        )

        for chunk in response_stream:
            if chunk.text:
                full_response += chunk.text
                # Yield each chunk as an SSE data event
                # Escape newlines within the chunk for SSE compliance
                safe_chunk = chunk.text.replace("\n", "\\n")
                yield f"data: {safe_chunk}\n\n"

        # Parse the complete response into structured data
        structured = _parse_review_response(full_response, request_id)

        # Emit final 'complete' event with structured JSON
        # Frontend switches from streaming text to structured display on this event
        complete_payload = json.dumps({
            "request_id": request_id,
            "data": structured,
            "meta": {"model": GEMINI_MODEL},
        })
        yield f"event: complete\ndata: {complete_payload}\n\n"

        logger.info(
            f"[{request_id}] Review complete — "
            f"{len(structured.get('issues', []))} issues, "
            f"{len(structured.get('strengths', []))} strengths"
        )

    except Exception as e:
        logger.exception(f"[{request_id}] Error during streaming code review")
        error_payload = json.dumps({
            "request_id": request_id,
            "error": {"code": "REVIEW_FAILED", "message": str(e)},
        })
        yield f"event: error\ndata: {error_payload}\n\n"


def _parse_review_response(raw: str, request_id: str) -> dict:
    """
    Parse Gemini's JSON response into structured review data.
    Falls back to a safe default if parsing fails.
    """
    try:
        clean = raw.strip()
        if clean.startswith("```"):
            clean = re.sub(r"^```(?:json)?\s*", "", clean)
            clean = re.sub(r"\s*```$", "", clean)

        parsed = json.loads(clean)

        # Validate and normalize severity values
        valid_severities = {"CRITICAL", "HIGH", "MEDIUM", "LOW"}
        valid_categories = {"security", "architecture", "correctness", "maintainability", "standards"}

        issues = []
        for issue in parsed.get("issues", []):
            severity = issue.get("severity", "MEDIUM").upper()
            if severity not in valid_severities:
                severity = "MEDIUM"
            category = issue.get("category", "standards").lower()
            if category not in valid_categories:
                category = "standards"
            issues.append({
                "severity": severity,
                "category": category,
                "message": issue.get("message", ""),
                "line_hint": issue.get("line_hint", ""),
            })

        return {
            "strengths": parsed.get("strengths", []),
            "issues": issues,
            "recommendations": parsed.get("recommendations", []),
            "summary": parsed.get("summary", "Review complete."),
        }

    except (json.JSONDecodeError, KeyError) as e:
        logger.warning(f"[{request_id}] Could not parse review JSON: {e}. Returning raw summary.")
        # Safe fallback — return the raw text as summary so nothing is lost
        return {
            "strengths": [],
            "issues": [],
            "recommendations": [],
            "summary": raw[:500] if raw else "Review could not be parsed.",
        }