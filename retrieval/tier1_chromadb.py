"""Tier 1 retrieval: ChromaDB vector search.

Embeds the query and performs cosine-similarity search against the local
ChromaDB collection. Only documents above the configured similarity threshold
are returned, so a cold/empty store correctly yields zero results and lets the
cascade escalate to Tier 2.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List

from config.settings import settings
from database.chromadb_client import query_similar
from models.schemas import Document
from utils.embeddings import get_embedding
from utils.logger import get_logger

logger = get_logger(__name__)


def retrieve_from_chromadb(query: str) -> List[Document]:
    """Tier 1: Query ChromaDB with cosine similarity."""
    logger.info(f"[Tier 1] Querying ChromaDB for: {query[:60]}")
    try:
        embedding = get_embedding(query)
        results = query_similar(embedding, n_results=settings.max_docs_per_query)

        ids = results.get("ids", [[]])[0]
        docs_field = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        documents: List[Document] = []
        for i, (doc_text, metadata, distance) in enumerate(zip(docs_field, metas, distances)):
            similarity = 1 - distance  # cosine distance -> similarity
            if similarity < settings.chromadb_similarity_threshold:
                logger.info(f"[Tier 1] Doc {i} below threshold ({similarity:.2f}), skipping")
                continue
            metadata = metadata or {}
            authors_raw = metadata.get("authors", "") or ""
            year_raw = metadata.get("year")
            documents.append(
                Document(
                    doc_id=ids[i],
                    title=metadata.get("title", "Unknown"),
                    abstract=doc_text or "",
                    authors=[a.strip() for a in authors_raw.split(",") if a.strip()],
                    url=metadata.get("url", ""),
                    source="chromadb",
                    year=int(year_raw) if str(year_raw).isdigit() else None,
                    fetched_at=datetime.now(timezone.utc),
                    retrieval_tier=1,
                    embedding_stored=True,
                )
            )

        logger.info(f"[Tier 1] Found {len(documents)} documents above threshold")
        return documents
    except Exception as e:  # noqa: BLE001
        logger.error(f"[Tier 1] ChromaDB query failed: {e}")
        return []
