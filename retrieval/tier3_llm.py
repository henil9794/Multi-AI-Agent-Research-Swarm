"""Tier 3 retrieval: LLM knowledge fallback.

When neither the vector store (Tier 1) nor live web sources (Tier 2) return
anything, the LLM produces a single knowledge-based document so the pipeline
always has *something* to synthesize and audit. The output is explicitly
labeled as knowledge-based rather than a live citation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List

from config.settings import settings
from models.schemas import Document
from utils.llm_client import chat_completion
from utils.logger import get_logger

logger = get_logger(__name__)

FALLBACK_PROMPT = """You are a research assistant with deep knowledge of academic literature.
The user is researching: "{query}"

No live documents were found. Provide a comprehensive knowledge-based response covering:
1. Key concepts and definitions
2. Major findings and theories in this area
3. Prominent researchers and seminal papers (with approximate years)
4. Current state of research and open questions

Be factual. Clearly label this as knowledge-based, not a live citation.
Format as a structured academic summary."""


def retrieve_from_llm(query: str) -> List[Document]:
    """Tier 3: LLM knowledge base as final fallback."""
    logger.info(f"[Tier 3] Using LLM fallback for: {query[:60]}")
    try:
        content = chat_completion(
            messages=[
                {"role": "system", "content": "You are an expert research synthesizer."},
                {"role": "user", "content": FALLBACK_PROMPT.format(query=query)},
            ],
            model=settings.openrouter_model,
            max_tokens=1500,
        )
        doc = Document(
            title=f"LLM Knowledge Summary: {query[:80]}",
            abstract=content,
            url="llm://knowledge-base",
            source="llm_fallback",
            fetched_at=datetime.now(timezone.utc),
            retrieval_tier=3,
        )
        logger.info("[Tier 3] LLM fallback returned a knowledge document")
        return [doc]
    except Exception as e:  # noqa: BLE001
        logger.error(f"[Tier 3] LLM fallback failed: {e}")
        return []
