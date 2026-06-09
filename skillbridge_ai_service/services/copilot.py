"""
services/copilot.py — SkillBridge AI Service

Interactive learning assistant for the Zen Workspace.

Supports:
- Conceptual explanations grounded to the current roadmap node
- Debugging help with code context
- Multi-turn conversation via in-memory session store

Session memory: stored in-process keyed by conversation_id.
Survives for the lifetime of the server process.
For production: swap _session_store for Redis.

Each session holds:
  - message history (user + assistant turns)
  - the node context it was started in
  - turn count
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from google import genai
from google.genai import types
from core.config import get_gemini_model, GEMINI_MODEL

logger = logging.getLogger(__name__)

# ── In-memory session store ───────────────────────────────────────────────────

@dataclass
class CopilotSession:
    conversation_id: str
    user_id: str
    current_node: str
    target_role: str
    history: list[dict] = field(default_factory=list)  # [{role, content}, ...]
    turn_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)


# Global session store — keyed by conversation_id
# In production: replace with Redis client
_session_store: dict[str, CopilotSession] = {}

# Max turns to keep in history — prevents token overflow on long sessions
MAX_HISTORY_TURNS = 10

# Session TTL in seconds — 2 hours
SESSION_TTL = 7200


def _get_or_create_session(
    conversation_id: str,
    user_id: str,
    current_node: str,
    target_role: str,
) -> CopilotSession:
    """Retrieve existing session or create a new one."""
    now = time.time()

    if conversation_id in _session_store:
        session = _session_store[conversation_id]
        # Update node context if user moved to a different node
        if current_node and current_node != session.current_node:
            logger.info(
                f"[{conversation_id}] Node context changed: "
                f"'{session.current_node}' → '{current_node}'"
            )
            session.current_node = current_node
        session.last_active = now
        return session

    # New session
    session = CopilotSession(
        conversation_id=conversation_id,
        user_id=user_id,
        current_node=current_node,
        target_role=target_role,
    )
    _session_store[conversation_id] = session
    logger.info(f"[{conversation_id}] New copilot session — node: '{current_node}', role: '{target_role}'")
    return session


def _prune_history(session: CopilotSession) -> list[dict]:
    """
    Return history trimmed to MAX_HISTORY_TURNS most recent turns.
    Keeps the conversation coherent without overflowing Gemini's context.
    One turn = one user message + one assistant response = 2 entries.
    """
    max_entries = MAX_HISTORY_TURNS * 2
    return session.history[-max_entries:] if len(session.history) > max_entries else session.history


def cleanup_expired_sessions() -> int:
    """
    Remove sessions that have been inactive beyond SESSION_TTL.
    Call this periodically (e.g. on a background task) to prevent memory growth.
    Returns number of sessions removed.
    """
    now = time.time()
    expired = [
        cid for cid, session in _session_store.items()
        if now - session.last_active > SESSION_TTL
    ]
    for cid in expired:
        del _session_store[cid]
    if expired:
        logger.info(f"Cleaned up {len(expired)} expired copilot sessions")
    return len(expired)


# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT_TEMPLATE = """You are an expert technical mentor on the SkillBridge learning platform.
You are helping a developer studying "{current_node}" on their path to becoming a {target_role}.

Your role:
- Answer questions clearly and concisely — assume the student has basic programming knowledge
- Keep explanations grounded to "{current_node}" unless they ask about something else
- When explaining concepts, use short code examples where helpful
- When helping debug, ask clarifying questions if the problem isn't clear
- Be encouraging but honest — if their approach has a flaw, say so directly

Keep responses focused and under 200 words unless a detailed explanation is genuinely needed.
Do not ask multiple questions at once — one follow-up maximum."""


def _build_suggested_topics(current_node: str, response_text: str) -> list[str]:
    """
    Extract 2-3 suggested next topics from the response context.
    Uses a lightweight heuristic — checks for technical terms mentioned
    in the response that could be explored further.

    For MVP this is kept simple. Could be enhanced with a second Gemini
    call asking "what should they explore next?" but that doubles latency.
    """
    # Common follow-up patterns per topic domain
    topic_followups: dict[str, list[str]] = {
        "docker": ["Docker Networking", "Docker Compose", "Multi-stage Builds"],
        "kubernetes": ["Kubernetes Services", "Helm Charts", "Kubernetes RBAC"],
        "postgresql": ["Database Indexing", "Query Optimization", "Transactions"],
        "react": ["React Hooks", "State Management", "React Performance"],
        "node": ["Express Middleware", "Async/Await Patterns", "Node.js Streams"],
        "python": ["Python Decorators", "Context Managers", "Type Hints"],
        "api": ["REST Best Practices", "API Authentication", "Rate Limiting"],
        "auth": ["JWT Deep Dive", "OAuth 2.0", "Session Management"],
        "sql": ["SQL Joins", "Database Normalization", "Stored Procedures"],
        "aws": ["IAM Policies", "S3 Storage Patterns", "AWS Lambda"],
    }

    node_lower = current_node.lower()
    for keyword, topics in topic_followups.items():
        if keyword in node_lower or keyword in response_text.lower():
            return topics[:2]

    # Generic fallback
    return ["Practice Exercise", "Common Pitfalls"]


# ── Core service ──────────────────────────────────────────────────────────────

def chat(
    conversation_id: str,
    user_id: str,
    message: str,
    current_node: str,
    target_role: str,
    request_id: str,
) -> dict:
    """
    Process one chat turn. Returns response message + suggested next topics.

    Uses Gemini's native multi-turn chat which manages
    the conversation history format internally.
    """
    logger.info(f"[{request_id}] Copilot chat — session: {conversation_id}, node: '{current_node}'")

    # Get or create session
    session = _get_or_create_session(conversation_id, user_id, current_node, target_role)

    # Build system instruction with current node context
    system_instruction = SYSTEM_PROMPT_TEMPLATE.format(
        current_node=current_node or "your current topic",
        target_role=target_role or "software engineer",
    )

    client = get_gemini_model()

    # Start chat with trimmed history
    trimmed_history = _prune_history(session)

    # Convert stored history to Gemini's expected format
    # Gemini expects: [{"role": "user"|"model", "parts": [{"text": "..."}]}]
    gemini_history = [
        {
            "role": entry["role"],
            "parts": [{"text": entry["content"]}],
        }
        for entry in trimmed_history
    ]

    chat_session = client.chats.create(model=GEMINI_MODEL, history=gemini_history)

    try:
        response = chat_session.send_message(
            message,
            config=types.GenerateContentConfig(temperature=0.4, max_output_tokens=512)
        )
        reply = response.text.strip()

    except Exception as e:
        logger.error(f"[{request_id}] Gemini chat error: {e}")
        raise RuntimeError(f"Copilot response failed: {e}")

    # Persist this turn to session history
    session.history.append({"role": "user", "content": message})
    session.history.append({"role": "model", "content": reply})
    session.turn_count += 1
    session.last_active = time.time()

    suggested = _build_suggested_topics(current_node, reply)

    logger.info(
        f"[{request_id}] Copilot responded — session turn {session.turn_count}, "
        f"history length: {len(session.history)}"
    )

    return {
        "message": reply,
        "suggested_next_topics": suggested,
        # Extended fields — not in base contract but useful for frontend
        "conversation_id": conversation_id,
        "turn_count": session.turn_count,
    }