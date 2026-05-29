"""PostgreSQL persistence via SQLAlchemy.

Defines ORM models that mirror ``database/migrations/init.sql`` and a
``save_session`` helper that persists a completed :class:`ResearchReport`
(session row + citations + audit log) in a single transaction.

All database access degrades gracefully: if PostgreSQL is unreachable, the
helpers log a warning and return without raising so the core research pipeline
still produces a report.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from config.settings import settings
from models.schemas import ResearchReport
from utils.logger import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


class ResearchSessionRow(Base):
    __tablename__ = "research_sessions"

    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    query: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="running")
    agents_used: Mapped[Optional[list]] = mapped_column(ARRAY(Text), nullable=True)
    retrieval_tiers: Mapped[Optional[list]] = mapped_column(ARRAY(Integer), nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    key_findings: Mapped[Optional[list]] = mapped_column(ARRAY(Text), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class CitationRow(Base):
    __tablename__ = "citations"

    citation_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("research_sessions.session_id")
    )
    doc_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    claim: Mapped[str] = mapped_column(Text, nullable=False)
    source_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    trust_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_hallucinated: Mapped[bool] = mapped_column(Boolean, default=False)
    auditor_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class AuditLogRow(Base):
    __tablename__ = "audit_logs"

    log_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("research_sessions.session_id")
    )
    total_claims: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    verified_claims: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    hallucinated_claims: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    hallucination_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    overall_trust_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class ConversationRow(Base):
    __tablename__ = "conversations"

    conversation_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title: Mapped[str] = mapped_column(Text, default="New conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class MessageRow(Base):
    __tablename__ = "messages"

    message_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.conversation_id")
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    session_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


_engine = None
_SessionLocal = None
_tables_ready = False


def get_engine():
    """Return a singleton SQLAlchemy engine."""
    global _engine
    if _engine is None:
        _engine = create_engine(settings.postgres_url, pool_pre_ping=True, future=True)
    return _engine


def get_session_factory():
    """Return a singleton session factory bound to the engine."""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)
    return _SessionLocal


def init_db() -> None:
    """Create all tables (idempotent). Mirrors ``init.sql`` via the ORM."""
    global _tables_ready
    Base.metadata.create_all(get_engine())
    _tables_ready = True


def _ensure_tables() -> None:
    """Create tables once per process if they don't already exist.

    Lets persistence work even when the SQL migration was never applied (e.g.
    a bare ``docker run postgres`` without the init.sql mount). ``create_all``
    uses ``checkfirst=True``, so it is a no-op when tables already exist.
    """
    global _tables_ready
    if _tables_ready:
        return
    init_db()


def _to_uuid(value: str) -> uuid.UUID:
    """Coerce a string to UUID, generating a new one if it isn't a valid UUID."""
    try:
        return uuid.UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        return uuid.uuid4()


def save_session(report: ResearchReport) -> bool:
    """Persist a completed research report to PostgreSQL.

    Writes the session row, all citations, and an audit-log summary in one
    transaction. Returns ``True`` on success, ``False`` if the database is
    unavailable (logged, not raised).
    """
    try:
        _ensure_tables()
        factory = get_session_factory()
        session_uuid = _to_uuid(report.session_id)
        audit = report.audit_result

        with factory() as db:
            db.merge(
                ResearchSessionRow(
                    session_id=session_uuid,
                    query=report.query,
                    status="completed",
                    agents_used=["scout", "archivist", "synthesizer", "auditor"],
                    retrieval_tiers=report.retrieval_tiers_used,
                    summary=report.summary,
                    key_findings=report.key_findings,
                    completed_at=datetime.now(timezone.utc),
                )
            )

            for c in report.citations:
                db.merge(
                    CitationRow(
                        citation_id=_to_uuid(c.citation_id),
                        session_id=session_uuid,
                        doc_id=c.doc_id,
                        claim=c.claim,
                        source_url=c.source_url,
                        trust_score=c.trust_score,
                        is_hallucinated=c.is_hallucinated,
                        auditor_note=c.auditor_note,
                    )
                )

            if audit is not None:
                db.add(
                    AuditLogRow(
                        log_id=uuid.uuid4(),
                        session_id=session_uuid,
                        total_claims=audit.total_claims,
                        verified_claims=audit.verified_claims,
                        hallucinated_claims=audit.hallucinated_claims,
                        hallucination_rate=audit.hallucination_rate,
                        overall_trust_score=audit.overall_trust_score,
                    )
                )

            db.commit()
        logger.info(f"Persisted session {report.session_id} to PostgreSQL")
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning(f"save_session failed (PostgreSQL unavailable?): {e}")
        return False


def get_report(session_id: str) -> Optional[dict]:
    """Fetch a stored research report (session + citations + audit) as a dict.

    Returns ``None`` if not found or the database is unavailable.
    """
    try:
        _ensure_tables()
        factory = get_session_factory()
        session_uuid = _to_uuid(session_id)
        with factory() as db:
            row = db.get(ResearchSessionRow, session_uuid)
            if row is None:
                return None
            citations = (
                db.query(CitationRow).filter(CitationRow.session_id == session_uuid).all()
            )
            audit = (
                db.query(AuditLogRow)
                .filter(AuditLogRow.session_id == session_uuid)
                .order_by(AuditLogRow.created_at.desc())
                .first()
            )
            return {
                "session_id": str(row.session_id),
                "query": row.query,
                "status": row.status,
                "summary": row.summary,
                "key_findings": row.key_findings or [],
                "retrieval_tiers_used": row.retrieval_tiers or [],
                "created_at": row.created_at.isoformat() if row.created_at else None,
                "completed_at": row.completed_at.isoformat() if row.completed_at else None,
                "citations": [
                    {
                        "claim": c.claim,
                        "source_url": c.source_url,
                        "trust_score": c.trust_score,
                        "is_hallucinated": c.is_hallucinated,
                        "auditor_note": c.auditor_note,
                    }
                    for c in citations
                ],
                "audit": (
                    {
                        "total_claims": audit.total_claims,
                        "verified_claims": audit.verified_claims,
                        "hallucinated_claims": audit.hallucinated_claims,
                        "hallucination_rate": audit.hallucination_rate,
                        "overall_trust_score": audit.overall_trust_score,
                    }
                    if audit is not None
                    else None
                ),
            }
    except Exception as e:  # noqa: BLE001
        logger.warning(f"get_report failed: {e}")
        return None
