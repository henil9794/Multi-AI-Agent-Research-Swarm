"""3-tier cascading retrieval orchestrator.

Tries each tier in order and stops at the first that returns documents:

    Tier 1 (ChromaDB)  ->  Tier 2 (live web)  ->  Tier 3 (LLM knowledge)

Tier 3 effectively guarantees a non-empty result, so retrieval never hard-fails.
Returns the documents alongside the list of tiers that were *attempted*.
"""

from __future__ import annotations

from typing import List, Tuple

from models.schemas import Document
from retrieval.tier1_chromadb import retrieve_from_chromadb
from retrieval.tier2_web import retrieve_live_web
from retrieval.tier3_llm import retrieve_from_llm
from utils.logger import get_logger

logger = get_logger(__name__)


def cascading_retrieve(query: str) -> Tuple[List[Document], List[int]]:
    """Run the 3-tier cascading fallback retrieval.

    Returns ``(documents, tiers_used)``. ``tiers_used`` records every tier that
    was attempted (so a Tier 2 hit reports ``[1, 2]``).
    """
    tiers_used: List[int] = []

    # Tier 1: ChromaDB vector store
    docs = retrieve_from_chromadb(query)
    tiers_used.append(1)
    if docs:
        logger.info(f"[Cascade] Tier 1 HIT - {len(docs)} docs")
        return docs, tiers_used

    logger.info("[Cascade] Tier 1 MISS - escalating to Tier 2")

    # Tier 2: Live web (Tavily + arXiv + Semantic Scholar)
    docs = retrieve_live_web(query)
    tiers_used.append(2)
    if docs:
        logger.info(f"[Cascade] Tier 2 HIT - {len(docs)} docs")
        return docs, tiers_used

    logger.info("[Cascade] Tier 2 MISS - escalating to Tier 3")

    # Tier 3: LLM knowledge fallback (always returns something)
    docs = retrieve_from_llm(query)
    tiers_used.append(3)
    logger.info(f"[Cascade] Tier 3 used - {len(docs)} fallback docs")
    return docs, tiers_used
