"""Scout agent — retrieval.

The Scout is the entry point of the swarm. It runs the 3-tier cascading
retrieval and feeds the raw documents into shared state for the Archivist.
"""

from __future__ import annotations

from graph.state import ResearchState
from retrieval.cascade import cascading_retrieve
from utils.logger import get_logger

logger = get_logger(__name__)


def scout_agent(state: ResearchState) -> dict:
    """Retrieve documents using the 3-tier cascade."""
    logger.info(f"[Scout] Starting retrieval for: {state['query']}")
    try:
        documents, tiers_used = cascading_retrieve(state["query"])
        logger.info(
            f"[Scout] Retrieval complete - {len(documents)} docs, tiers: {tiers_used}"
        )
        return {
            "retrieved_documents": documents,
            "retrieval_tiers_used": tiers_used,
            "current_agent": "archivist",
        }
    except Exception as e:  # noqa: BLE001
        logger.error(f"[Scout] Failed: {e}")
        return {"error": str(e), "current_agent": "archivist"}
