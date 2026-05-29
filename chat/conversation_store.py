"""Conversation + message persistence.

Durable storage is PostgreSQL (the ``conversations`` / ``messages`` tables); an
in-memory cache fronts it so a turn never fails just because the DB hiccups.
All DB access is best-effort: on error we fall back to the in-process cache and
log a warning, mirroring the rest of the codebase.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Optional

from database.postgres import (
    ConversationRow,
    MessageRow,
    _ensure_tables,
    _to_uuid,
    get_session_factory,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# In-process cache: conversation_id -> {title, created_at, updated_at, messages: [..]}
_MEM: dict[str, dict] = {}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def create_conversation(title: str = "New conversation", conversation_id: Optional[str] = None) -> str:
    """Create a conversation and return its id."""
    cid = conversation_id or str(uuid.uuid4())
    _MEM[cid] = {"title": title, "created_at": _now(), "updated_at": _now(), "messages": []}
    try:
        _ensure_tables()
        factory = get_session_factory()
        with factory() as db:
            db.merge(
                ConversationRow(
                    conversation_id=_to_uuid(cid),
                    title=title,
                    created_at=_now(),
                    updated_at=_now(),
                )
            )
            db.commit()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"create_conversation DB write failed (using memory): {e}")
    return cid


def conversation_exists(conversation_id: str) -> bool:
    if conversation_id in _MEM:
        return True
    try:
        _ensure_tables()
        factory = get_session_factory()
        with factory() as db:
            return db.get(ConversationRow, _to_uuid(conversation_id)) is not None
    except Exception:  # noqa: BLE001
        return False


def set_title(conversation_id: str, title: str) -> None:
    if conversation_id in _MEM:
        _MEM[conversation_id]["title"] = title
    try:
        factory = get_session_factory()
        with factory() as db:
            row = db.get(ConversationRow, _to_uuid(conversation_id))
            if row is not None:
                row.title = title
                row.updated_at = _now()
                db.commit()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"set_title failed: {e}")


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    intent: Optional[str] = None,
    session_id: Optional[str] = None,
) -> str:
    """Append a message to a conversation and return its id."""
    message_id = str(uuid.uuid4())
    record = {
        "message_id": message_id,
        "role": role,
        "content": content,
        "intent": intent,
        "session_id": session_id,
        "created_at": _now(),
    }
    _MEM.setdefault(
        conversation_id,
        {"title": "New conversation", "created_at": _now(), "updated_at": _now(), "messages": []},
    )
    _MEM[conversation_id]["messages"].append(record)
    _MEM[conversation_id]["updated_at"] = _now()

    try:
        _ensure_tables()
        factory = get_session_factory()
        with factory() as db:
            db.add(
                MessageRow(
                    message_id=_to_uuid(message_id),
                    conversation_id=_to_uuid(conversation_id),
                    role=role,
                    content=content,
                    intent=intent,
                    session_id=_to_uuid(session_id) if session_id else None,
                )
            )
            row = db.get(ConversationRow, _to_uuid(conversation_id))
            if row is not None:
                row.updated_at = _now()
            db.commit()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"add_message DB write failed (kept in memory): {e}")
    return message_id


def get_messages(conversation_id: str) -> List[dict]:
    """Return all messages for a conversation (newest last)."""
    if conversation_id in _MEM:
        return list(_MEM[conversation_id]["messages"])
    try:
        factory = get_session_factory()
        with factory() as db:
            rows = (
                db.query(MessageRow)
                .filter(MessageRow.conversation_id == _to_uuid(conversation_id))
                .order_by(MessageRow.created_at.asc())
                .all()
            )
            messages = [
                {
                    "message_id": str(r.message_id),
                    "role": r.role,
                    "content": r.content,
                    "intent": r.intent,
                    "session_id": str(r.session_id) if r.session_id else None,
                    "created_at": r.created_at,
                }
                for r in rows
            ]
            # Warm the cache for subsequent turns in this process.
            _MEM[conversation_id] = {
                "title": "New conversation",
                "created_at": _now(),
                "updated_at": _now(),
                "messages": messages,
            }
            return list(messages)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"get_messages failed: {e}")
        return []


def list_conversations(limit: int = 50) -> List[dict]:
    """Return recent conversations (id, title, updated_at)."""
    try:
        factory = get_session_factory()
        with factory() as db:
            rows = (
                db.query(ConversationRow)
                .order_by(ConversationRow.updated_at.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "conversation_id": str(r.conversation_id),
                    "title": r.title,
                    "updated_at": r.updated_at.isoformat() if r.updated_at else None,
                }
                for r in rows
            ]
    except Exception as e:  # noqa: BLE001
        logger.warning(f"list_conversations failed (using memory): {e}")
        return [
            {
                "conversation_id": cid,
                "title": data["title"],
                "updated_at": data["updated_at"].isoformat(),
            }
            for cid, data in _MEM.items()
        ]


def get_last_report(conversation_id: str) -> Optional[dict]:
    """Return the most recent assistant turn that produced a research report.

    Used by the 'follow_up' route to answer from prior context without re-running
    the swarm. Returns ``{summary, session_id}`` or ``None``.
    """
    for msg in reversed(get_messages(conversation_id)):
        if msg["role"] == "assistant" and msg.get("session_id"):
            return {"summary": msg["content"], "session_id": msg["session_id"]}
    return None
