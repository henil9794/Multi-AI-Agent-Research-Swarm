"""Conversation manager.

Orchestrates a single chat turn and yields a stream of typed events that the
API serializes as SSE and any frontend (Chainlit now, React later) renders.

Event types (each is a dict with a ``type`` key):
    conversation  {conversation_id}
    intent        {intent}
    agent_step    {agent, status, detail, elapsed_ms}
    token         {text}                      (reserved for token streaming)
    citations     {items: [...]}
    audit         {total, verified, hallucinated, trust_score, tiers}
    final         {message_id, session_id?, content, key_findings}
    error         {message}
    done          {}
"""

from __future__ import annotations

import time
import uuid
from typing import Iterator, List, Optional

from chat import conversation_store as store
from chat.router import classify_intent
from config.settings import settings
from graph.state import ResearchState
from graph.workflow import build_research_graph
from utils.llm_client import chat_completion
from utils.logger import get_logger

logger = get_logger(__name__)

# Friendly labels for each swarm node.
_AGENT_LABELS = {
    "scout": "Scout",
    "archivist": "Archivist",
    "synthesizer": "Synthesizer",
    "auditor": "Auditor",
}


def _history_as_messages(history: List[dict], limit: int = 8) -> List[dict]:
    """Convert stored history into chat-completion messages (user/assistant only)."""
    msgs = []
    for h in history[-limit:]:
        if h["role"] in ("user", "assistant"):
            msgs.append({"role": h["role"], "content": h["content"]})
    return msgs


def _step_detail(node: str, update: dict) -> str:
    """Human-readable detail for an agent_step event."""
    if node == "scout":
        docs = update.get("retrieved_documents", []) or []
        tiers = update.get("retrieval_tiers_used", []) or []
        return f"Retrieved {len(docs)} documents (tiers {sorted(set(tiers))})"
    if node == "archivist":
        return f"Embedded & stored {len(update.get('embedded_doc_ids', []) or [])} new documents"
    if node == "synthesizer":
        kf = update.get("key_findings") or []
        return f"Drafted summary with {len(kf)} key findings"
    if node == "auditor":
        audit = update.get("audit_result")
        if audit is not None:
            return (
                f"Verified {audit.verified_claims}/{audit.total_claims} claims, "
                f"trust {audit.overall_trust_score:.0%}"
            )
        return "Audit complete"
    return "done"


def _run_chitchat(message: str, history: List[dict]) -> str:
    return chat_completion(
        messages=[
            {
                "role": "system",
                "content": "You are the friendly assistant for a multi-agent research swarm. "
                "Be concise. If the user wants research, invite them to ask a question.",
            },
            *_history_as_messages(history),
            {"role": "user", "content": message},
        ],
        model=settings.openrouter_fast_model,
        max_tokens=300,
        temperature=0.5,
    )


def _run_follow_up(message: str, prior_summary: str) -> str:
    return chat_completion(
        messages=[
            {
                "role": "system",
                "content": "Answer the user's follow-up using ONLY the prior research summary "
                "below. If it genuinely requires new sources, say so briefly and suggest "
                "rephrasing as a new research question.",
            },
            {
                "role": "user",
                "content": f"Prior research summary:\n\"\"\"\n{prior_summary}\n\"\"\"\n\n"
                f"Follow-up question: {message}",
            },
        ],
        model=settings.openrouter_model,
        max_tokens=900,
        temperature=0.2,
    )


def _run_research(query: str) -> Iterator[dict]:
    """Stream the swarm graph, yielding agent_step events and a final payload.

    The final dict (type 'final') is yielded last and carries the report.
    """
    app = build_research_graph()
    session_id = str(uuid.uuid4())
    initial_state: ResearchState = {
        "session_id": session_id,
        "query": query,
        "retrieved_documents": [],
        "retrieval_tiers_used": [],
        "embedded_doc_ids": [],
        "draft_summary": None,
        "key_findings": None,
        "audit_result": None,
        "final_report": None,
        "error": None,
        "current_agent": "scout",
    }

    final_report = None
    audit_result = None
    last_t = time.perf_counter()

    for chunk in app.stream(initial_state, stream_mode="updates"):
        for node, update in chunk.items():
            if node not in _AGENT_LABELS:
                continue
            now = time.perf_counter()
            elapsed_ms = int((now - last_t) * 1000)
            last_t = now
            yield {
                "type": "agent_step",
                "agent": _AGENT_LABELS[node],
                "status": "done",
                "detail": _step_detail(node, update),
                "elapsed_ms": elapsed_ms,
            }
            if node == "auditor":
                final_report = update.get("final_report")
                audit_result = update.get("audit_result")

    # Emit citations + audit + final from the captured report.
    if final_report is not None:
        if audit_result is not None:
            yield {
                "type": "citations",
                "items": [
                    {
                        "claim": c.claim,
                        "source_url": c.source_url,
                        "trust_score": c.trust_score,
                        "is_hallucinated": c.is_hallucinated,
                    }
                    for c in final_report.citations
                ],
            }
            yield {
                "type": "audit",
                "total": audit_result.total_claims,
                "verified": audit_result.verified_claims,
                "hallucinated": audit_result.hallucinated_claims,
                "trust_score": audit_result.overall_trust_score,
                "tiers": final_report.retrieval_tiers_used,
            }
        yield {
            "type": "final",
            "session_id": session_id,
            "content": final_report.summary or "",
            "key_findings": final_report.key_findings or [],
        }
    else:
        yield {"type": "final", "session_id": session_id, "content": "No report generated.", "key_findings": []}


def run_turn(conversation_id: Optional[str], message: str) -> Iterator[dict]:
    """Run one chat turn, yielding a stream of event dicts."""
    # 1. Resolve / create the conversation.
    if not conversation_id or not store.conversation_exists(conversation_id):
        conversation_id = store.create_conversation(title=message[:60], conversation_id=conversation_id)
    yield {"type": "conversation", "conversation_id": conversation_id}

    history = store.get_messages(conversation_id)
    store.add_message(conversation_id, "user", message)

    # 2. Route.
    has_report = store.get_last_report(conversation_id) is not None
    intent = classify_intent(message, history, has_report)
    yield {"type": "intent", "intent": intent}

    assistant_content = ""
    session_id: Optional[str] = None

    try:
        if intent == "chitchat":
            assistant_content = _run_chitchat(message, history)
            yield {"type": "final", "session_id": None, "content": assistant_content, "key_findings": []}

        elif intent == "follow_up":
            prior = store.get_last_report(conversation_id)
            yield {
                "type": "agent_step",
                "agent": "Context",
                "status": "done",
                "detail": "Answering from the prior research report (no new retrieval)",
                "elapsed_ms": 0,
            }
            assistant_content = _run_follow_up(message, prior["summary"] if prior else "")
            session_id = prior["session_id"] if prior else None
            yield {"type": "final", "session_id": session_id, "content": assistant_content, "key_findings": []}

        else:  # new_research or refinement
            final_payload = None
            for ev in _run_research(message):
                if ev["type"] == "final":
                    final_payload = ev
                yield ev
            if final_payload:
                assistant_content = final_payload.get("content", "")
                session_id = final_payload.get("session_id")

    except Exception as e:  # noqa: BLE001
        logger.error(f"[Manager] turn failed: {e}")
        yield {"type": "error", "message": str(e)}
        assistant_content = assistant_content or f"Sorry, something went wrong: {e}"

    # 3. Persist the assistant turn (links to the research session if any).
    msg_id = store.add_message(
        conversation_id, "assistant", assistant_content, intent=intent, session_id=session_id
    )
    yield {"type": "done", "message_id": msg_id}
