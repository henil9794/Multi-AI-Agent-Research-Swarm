"""Cold-start seeding of ChromaDB with arXiv papers.

Fetches papers from the arXiv API across a few broad categories and stores them
in ChromaDB so the very first queries can produce Tier 1 hits instead of always
escalating to live web search.

Note: the original spec mentioned the HuggingFace ``arXiv`` dataset. To avoid an
extra heavy dependency (``datasets``), this implementation uses the already-
required ``arxiv`` package as the paper source — same end result: arXiv papers
embedded into the vector store.
"""

from __future__ import annotations

import arxiv

from database.chromadb_client import upsert_document
from utils.embeddings import get_embedding
from utils.logger import get_logger

logger = get_logger(__name__)

_SEED_QUERIES = [
    "cat:cs.CL",  # computation and language (NLP)
    "cat:cs.LG",  # machine learning
    "cat:cs.AI",  # artificial intelligence
    "cat:cs.CV",  # computer vision
]


def preload_arxiv(limit: int = 500) -> int:
    """Seed ChromaDB with up to ``limit`` arXiv papers. Returns the count stored."""
    logger.info(f"[Preload] Seeding ChromaDB with up to {limit} arXiv papers")
    per_query = max(1, limit // len(_SEED_QUERIES))
    stored = 0

    for category in _SEED_QUERIES:
        if stored >= limit:
            break
        try:
            search = arxiv.Search(
                query=category,
                max_results=per_query,
                sort_by=arxiv.SortCriterion.SubmittedDate,
            )
            for result in arxiv.Client().results(search):
                if stored >= limit:
                    break
                doc_id = result.entry_id.split("/")[-1]
                text = f"{result.title}. {result.summary}"
                try:
                    embedding = get_embedding(text)
                    upsert_document(
                        doc_id=doc_id,
                        text=text,
                        embedding=embedding,
                        metadata={
                            "title": result.title,
                            "url": result.pdf_url or result.entry_id,
                            "source": "arxiv",
                            "year": str(result.published.year if result.published else ""),
                            "authors": ", ".join(str(a) for a in result.authors[:5]),
                        },
                    )
                    stored += 1
                    if stored % 25 == 0:
                        logger.info(f"[Preload] Stored {stored} papers so far")
                except Exception as e:  # noqa: BLE001
                    logger.error(f"[Preload] Failed to store {doc_id}: {e}")
        except Exception as e:  # noqa: BLE001
            logger.error(f"[Preload] arXiv query '{category}' failed: {e}")

    logger.info(f"[Preload] Done - {stored} papers stored in ChromaDB")
    return stored
