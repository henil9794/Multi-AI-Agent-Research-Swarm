"""Canonical FastAPI surface for the Research Swarm.

This is the single contract every frontend uses — the Chainlit chat client
today, and a React dashboard later. Endpoints are versioned under ``/api/v1``,
CORS is enabled, responses are typed (OpenAPI), and the chat turn streams via
Server-Sent Events (SSE).

Run with::

    uvicorn api:app --reload          # http://127.0.0.1:8000/docs

Endpoints
---------
    GET  /health
    POST /api/v1/chat                 -> SSE stream of turn events
    GET  /api/v1/conversations        -> recent conversations
    GET  /api/v1/conversations/{id}   -> full transcript
    GET  /api/v1/sessions/{id}        -> stored ResearchReport
    POST /api/v1/research             -> one-shot, non-streaming run
"""

from __future__ import annotations

import json
from typing import List, Optional

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from chat import conversation_store as store
from chat.manager import run_turn
from database.postgres import get_report
from graph.workflow import run_research
from models.schemas import ChatRequest, ResearchReport
from utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Multi-Agent Research Swarm",
    description="Scout / Archivist / Synthesizer / Auditor research pipeline with a chat layer.",
    version="1.0.0",
)

# CORS — permissive in dev so a separate React dev server can call the API.
# Lock `allow_origins` down to your dashboard's origin(s) in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

v1 = APIRouter(prefix="/api/v1", tags=["v1"])


# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #
@app.get("/health")
def health() -> dict:
    """Liveness probe."""
    return {"status": "ok"}


# --------------------------------------------------------------------------- #
# Chat (SSE streaming)
# --------------------------------------------------------------------------- #
def _sse(event: dict) -> str:
    """Format an event dict as a Server-Sent Event frame."""
    etype = event.get("type", "message")
    return f"event: {etype}\ndata: {json.dumps(event, default=str)}\n\n"


@v1.post("/chat")
def chat(request: ChatRequest):
    """Run one chat turn and stream typed events as SSE.

    The body is ``{message, conversation_id?}``. A new conversation is created
    when ``conversation_id`` is omitted; the assigned id is returned in the
    first ``conversation`` event.
    """
    if not request.message.strip():
        raise HTTPException(status_code=422, detail="message must not be empty")

    def event_stream():
        try:
            for event in run_turn(request.conversation_id, request.message):
                yield _sse(event)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[API] /chat stream failed: {e}")
            yield _sse({"type": "error", "message": str(e)})

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)


# --------------------------------------------------------------------------- #
# Conversations
# --------------------------------------------------------------------------- #
@v1.get("/conversations")
def list_conversations(limit: int = 50) -> dict:
    """List recent conversations (id, title, updated_at)."""
    return {"conversations": store.list_conversations(limit=limit)}


@v1.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str) -> dict:
    """Return the full transcript for a conversation."""
    messages = store.get_messages(conversation_id)
    if not messages and not store.conversation_exists(conversation_id):
        raise HTTPException(status_code=404, detail="conversation not found")
    return {"conversation_id": conversation_id, "messages": messages}


# --------------------------------------------------------------------------- #
# Sessions (stored research reports)
# --------------------------------------------------------------------------- #
@v1.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    """Return a stored research report (session + citations + audit)."""
    report = get_report(session_id)
    if report is None:
        raise HTTPException(status_code=404, detail="session not found")
    return report


# --------------------------------------------------------------------------- #
# One-shot research (non-streaming) — handy for a "generate report" button
# --------------------------------------------------------------------------- #
class ResearchRequest(BaseModel):
    query: str


class ResearchResponse(BaseModel):
    report: Optional[ResearchReport] = None
    error: Optional[str] = None


@v1.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest) -> ResearchResponse:
    """Run the full pipeline once and return the report (no streaming)."""
    if not request.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")
    logger.info(f"[API] /research query: {request.query}")
    state = run_research(request.query)
    report = state.get("final_report")
    if report is None:
        return ResearchResponse(error=state.get("error") or "No report generated")
    return ResearchResponse(report=report)


app.include_router(v1)
