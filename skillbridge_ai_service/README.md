# SkillBridge AI Service

FastAPI service providing AI-driven career development features. Requires Gemini API key and Qdrant vector DB.

**Run:** `uvicorn main:app --reload --port 8001`

## Endpoints

### Resume Analysis
- **POST** `/v1/analyze-resume`  
  Resume upload + analysis. Returns structured assessment (skills, proficiency, recommendations).

### Skill Gap Analysis
- **POST** `/v1/analyze-skill-gap`  
  Current skills → target role. Returns prioritized gaps with learning stages.

### Roadmap Generation
- **POST** `/v1/generate-roadmap`  
  Target role + experience level. Returns learning roadmap with stages and milestones.

### Code Review
- **POST** `/v1/review-code`  
  Code submission. Streams review as SSE events. Final `complete` event contains structured JSON (issues, strengths, suggestions).

### Copilot (Chat)
- **POST** `/v1/chat` — Send message, get response
- **GET** `/v1/chat/{id}` — Get session info
- **DELETE** `/v1/chat/{id}` — Clear session

## Environment
- `GEMINI_API_KEY` — Required
- `QDRANT_URL` — Vector DB (default: `http://localhost:6333`)

All responses follow standard contract format: `{ status, data, error }`.
