"""Pydantic data models shared across the Research Swarm.

These schemas define the canonical shape of every piece of data that flows
through the pipeline: retrieved documents, citations, sessions, audit results,
and the final report.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    """Timezone-aware UTC timestamp (``datetime.utcnow`` is deprecated)."""
    return datetime.now(timezone.utc)


class Document(BaseModel):
    """A single retrieved document from any tier/source."""

    doc_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    abstract: str
    full_text: Optional[str] = None
    authors: List[str] = Field(default_factory=list)
    url: str
    source: Literal[
        "chromadb", "tavily", "arxiv", "semantic_scholar", "wikipedia", "llm_fallback"
    ]
    year: Optional[int] = None
    fetched_at: datetime = Field(default_factory=_utcnow)
    retrieval_tier: Literal[1, 2, 3]
    embedding_stored: bool = False


class Citation(BaseModel):
    """A claim mapped to a source, scored for trustworthiness by the Auditor."""

    citation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    doc_id: str
    claim: str                       # the claim being cited
    source_url: str
    trust_score: float               # 0.0 to 1.0, set by Auditor
    is_hallucinated: bool = False
    auditor_note: Optional[str] = None


class ResearchSession(BaseModel):
    """Metadata describing a single research run."""

    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str
    status: Literal["running", "completed", "failed"] = "running"
    agents_used: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)
    completed_at: Optional[datetime] = None


class AuditResult(BaseModel):
    """Aggregated output of the Auditor agent."""

    session_id: str
    total_claims: int
    verified_claims: int
    hallucinated_claims: int
    hallucination_rate: float
    citations: List[Citation]
    overall_trust_score: float


class ResearchReport(BaseModel):
    """The final, user-facing artifact produced by the swarm."""

    session_id: str
    query: str
    summary: str
    key_findings: List[str]
    citations: List[Citation]
    audit_result: AuditResult
    retrieval_tiers_used: List[int]
    created_at: datetime = Field(default_factory=_utcnow)


# ---------------------------------------------------------------------------
# Chat layer
# ---------------------------------------------------------------------------

# Intent assigned to each incoming chat message by the conversation router.
Intent = Literal["new_research", "refinement", "follow_up", "chitchat"]


class ChatMessage(BaseModel):
    """A single turn in a conversation."""

    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: Literal["user", "assistant", "system"]
    content: str
    intent: Optional[Intent] = None
    session_id: Optional[str] = None  # set when an assistant turn produced a research report
    created_at: datetime = Field(default_factory=_utcnow)


class Conversation(BaseModel):
    """A chat thread plus its message history."""

    conversation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = "New conversation"
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)
    messages: List[ChatMessage] = Field(default_factory=list)


class ConversationSummary(BaseModel):
    """Lightweight conversation row for list views."""

    conversation_id: str
    title: str
    updated_at: datetime


class ChatRequest(BaseModel):
    """Body for ``POST /api/v1/chat``."""

    message: str
    conversation_id: Optional[str] = None
