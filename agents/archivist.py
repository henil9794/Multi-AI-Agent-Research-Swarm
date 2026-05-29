"""Archivist agent — embed & store.

Takes the Scout's documents, generates embeddings, and stores them in ChromaDB
so future queries can hit Tier 1. Documents already embedded (Tier 1 hits) are
skipped.
"""

from __future__ import annotations

from database.chromadb_client import upsert_document
from graph.state import ResearchState
from utils.embeddings import get_embedding
from utils.logger import get_logger

logger = get_logger(__name__)


def archivist_agent(state: ResearchState) -> dict:
    """Embed and persist newly-retrieved documents into the vector store."""
    logger.info("[Archivist] Starting embedding and storage")
    docs = state.get("retrieved_documents", [])
    embedded_ids: list[str] = []

    for doc in docs:
        if doc.embedding_stored:
            logger.info(f"[Archivist] Skipping already-stored doc: {doc.doc_id}")
            continue
        try:
            text_to_embed = f"{doc.title}. {doc.abstract}"
            embedding = get_embedding(text_to_embed)
            upsert_document(
                doc_id=doc.doc_id,
                text=text_to_embed,
                embedding=embedding,
                metadata={
                    "title": doc.title,
                    "url": doc.url,
                    "source": doc.source,
                    "year": str(doc.year or ""),
                    "authors": ", ".join(doc.authors[:5]),
                },
            )
            embedded_ids.append(doc.doc_id)
            logger.info(f"[Archivist] Embedded and stored: {doc.title[:50]}")
        except Exception as e:  # noqa: BLE001
            logger.error(f"[Archivist] Failed to embed {doc.doc_id}: {e}")

    logger.info(f"[Archivist] Stored {len(embedded_ids)} new documents")
    return {
        "embedded_doc_ids": embedded_ids,
        "current_agent": "synthesizer",
    }
