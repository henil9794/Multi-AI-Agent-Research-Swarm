"""LangGraph StateGraph assembly and the top-level ``run_research`` entrypoint.

Pipeline::

    scout -> archivist -> synthesizer -> auditor -> END
       \__________________________________^  (on error, skip to auditor)
"""

from __future__ import annotations

import uuid

from langgraph.graph import END, StateGraph

from graph.nodes import archivist_node, auditor_node, scout_node, synthesizer_node
from graph.state import ResearchState
from utils.logger import get_logger

logger = get_logger(__name__)


def route_after_scout(state: ResearchState) -> str:
    """If the Scout errored, skip straight to the Auditor; otherwise archive."""
    if state.get("error"):
        return "auditor"
    return "archivist"


def build_research_graph():
    """Build and compile the research StateGraph."""
    graph = StateGraph(ResearchState)

    graph.add_node("scout", scout_node)
    graph.add_node("archivist", archivist_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("auditor", auditor_node)

    graph.set_entry_point("scout")
    graph.add_conditional_edges(
        "scout",
        route_after_scout,
        {"archivist": "archivist", "auditor": "auditor"},
    )
    graph.add_edge("archivist", "synthesizer")
    graph.add_edge("synthesizer", "auditor")
    graph.add_edge("auditor", END)

    return graph.compile()


def run_research(query: str) -> dict:
    """Run the full research pipeline for ``query`` and return the final state."""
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

    logger.info(f"Starting research session {session_id} for: {query}")
    final_state = app.invoke(initial_state)
    return final_state
