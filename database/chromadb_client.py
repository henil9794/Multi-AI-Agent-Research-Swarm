"""ChromaDB client and collection management.

Provides a lazily-initialized persistent ChromaDB client plus thin helpers for
upserting and querying document embeddings. The collection uses cosine space to
match the similarity threshold logic in Tier 1 retrieval.
"""

from __future__ import annotations

from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from config.settings import settings

_client: Optional[chromadb.ClientAPI] = None
_collection = None


def get_chroma_client() -> chromadb.ClientAPI:
    """Return a singleton persistent ChromaDB client."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=settings.chromadb_path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def get_collection():
    """Return the singleton research-papers collection (cosine space)."""
    global _collection
    if _collection is None:
        client = get_chroma_client()
        _collection = client.get_or_create_collection(
            name=settings.chromadb_collection,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def upsert_document(doc_id: str, text: str, embedding: List[float], metadata: dict) -> None:
    """Insert or update a single document with its embedding and metadata."""
    col = get_collection()
    col.upsert(
        ids=[doc_id],
        documents=[text],
        embeddings=[embedding],
        metadatas=[metadata],
    )


def query_similar(query_embedding: List[float], n_results: int = 5) -> dict:
    """Return the ``n_results`` most similar documents to ``query_embedding``."""
    col = get_collection()
    # Never ask for more results than exist, or Chroma warns/clamps.
    count = col.count()
    if count == 0:
        return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    return col.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, count),
        include=["documents", "metadatas", "distances"],
    )


def reset_collection() -> None:
    """Delete and recreate the collection (useful for tests / re-seeding)."""
    global _collection
    client = get_chroma_client()
    try:
        client.delete_collection(settings.chromadb_collection)
    except Exception:  # noqa: BLE001 - collection may not exist yet
        pass
    _collection = None
    get_collection()
