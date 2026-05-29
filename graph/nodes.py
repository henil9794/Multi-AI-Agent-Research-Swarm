"""LangGraph node functions.

Thin wrappers around the four agents that add cross-cutting concerns:

* After every node, the (best-effort) current state is cached to Redis.
* After the Auditor, the final report is persisted to PostgreSQL.

Each wrapper returns the agent's partial-state update unchanged so LangGraph's
reducers continue to work.
"""

from __future__ import annotations

from agents.archivist import archivist_agent
from agents.auditor import auditor_agent
from agents.scout import scout_agent
from agents.synthesizer import synthesizer_agent
from database.postgres import save_session
from database.redis_client import cache_state
from graph.state import ResearchState
from utils.logger import get_logger

logger = get_logger(__name__)


def _cache(session_id: str, update: dict) -> None:
    """Best-effort cache of a node's partial update keyed by session."""
    if session_id:
        cache_state(session_id, {"last_update_keys": list(update.keys())})


def scout_node(state: ResearchState) -> dict:
    update = scout_agent(state)
    _cache(state.get("session_id", ""), update)
    return update


def archivist_node(state: ResearchState) -> dict:
    update = archivist_agent(state)
    _cache(state.get("session_id", ""), update)
    return update


def synthesizer_node(state: ResearchState) -> dict:
    update = synthesizer_agent(state)
    _cache(state.get("session_id", ""), update)
    return update


def auditor_node(state: ResearchState) -> dict:
    update = auditor_agent(state)
    report = update.get("final_report")
    if report is not None:
        save_session(report)  # persists to PostgreSQL (no-op if unavailable)
    _cache(state.get("session_id", ""), update)
    return update
